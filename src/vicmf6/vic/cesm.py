"""Run VIC alongside MF6 using the CESM driver.

VicCesmRuntime runs on the controller. It sends groundwater heads once per
exchange window and weather once per VIC step. Each worker keeps VIC in memory
so the next window starts with the soil moisture and snow left by the last one.
The C bridge reads and writes VIC's native fields. Python schedules the steps
and returns the window totals to the coupler.
"""

from __future__ import annotations

import ctypes
import shutil
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np

from ..errors import VicRuntimeError
from ..model_inputs.vic_global import _vic_entries
from ..schedule import vic_record_count
from .global_file import _seconds_since_midnight, render_directives
from .records import VicWindowResult

WEATHER_FIELDS = ("AIR_TEMP", "PREC", "PRESSURE", "SWDOWN", "LWDOWN", "VP", "WIND")


def exchange_environment(config) -> dict[str, str]:
    return {
        **config.environment,
        "VIC_GW_FORMULATION": "head",
        "VIC_GW_REFERENCE_DEPTH": "base",
        "VIC_GW_EXCHANGE_LENGTH_M": f"{config.exchange_length_m:.17g}",
        "VIC_GW_TEST_KA_SCALE": f"{config.exchange_conductivity_scale:.17g}",
        "VIC_GW_MAX_DRAIN_FRACTION": "1.0",
    }


class VicCesmRuntime:
    def __init__(self, config, exchange_table, *, logger):
        self.config = config
        self.exchange_table = exchange_table
        self.logger = logger
        self.global_lines = config.global_file.read_text(encoding="utf-8").splitlines()
        self.entries = _vic_entries(self.global_lines)
        self.weather_names = dict(value.split() for value in self.entries["FORCE_TYPE"])
        if set(self.weather_names) != set(WEATHER_FIELDS):
            raise VicRuntimeError(f"CESM requires FORCE_TYPE entries: {WEATHER_FIELDS}")
        self.steps_per_day = int(self.entries["MODEL_STEPS_PER_DAY"][0])
        self.step = timedelta(seconds=86400 // self.steps_per_day)
        for key in ("SNOW_STEPS_PER_DAY", "RUNOFF_STEPS_PER_DAY"):
            if int(self.entries[key][0]) != self.steps_per_day:
                raise VicRuntimeError(
                    "Native CESM requires equal model, snow and runoff timesteps"
                )
        if self.entries.get("CALENDAR", ["PROLEPTIC_GREGORIAN"])[0].upper() not in {
            "STANDARD",
            "GREGORIAN",
            "PROLEPTIC_GREGORIAN",
        }:
            raise VicRuntimeError("CESM requires a Gregorian calendar")
        self.children = None
        self.forcing = None
        self.forcing_year = None

    def _write_global_file(self, work, window):
        replacements = {
            "DOMAIN": self.config.domain_file,
            "PARAMETERS": self.config.parameters_file,
            "RESULT_DIR": self.config.outputs_directory,
            "LOG_DIR": str(work) + "/",
            "AGGFREQ": f"NSTEPS {vic_record_count(self.steps_per_day, window.duration_days)}",
            "STATE_FORMAT": "NETCDF4_CLASSIC",
            "INIT_STATE": self.config.initial_state,
        }
        if "CONSTANTS" in self.entries:
            replacements["CONSTANTS"] = (
                self.config.working_directory / self.entries["CONSTANTS"][0]
            ).resolve()
        # The CESM clock and forcing arrays supply these settings at runtime.
        # Keep the soil, vegetation and output choices from the study template.
        omitted = {
            "MODEL_STEPS_PER_DAY",
            "SNOW_STEPS_PER_DAY",
            "RUNOFF_STEPS_PER_DAY",
            "STARTYEAR",
            "STARTMONTH",
            "STARTDAY",
            "STARTSEC",
            "NRECS",
            "ENDYEAR",
            "ENDMONTH",
            "ENDDAY",
            "CALENDAR",
            "FORCING1",
            "FORCE_TYPE",
            "STATEYEAR",
            "STATEMONTH",
            "STATEDAY",
            "STATESEC",
            "STATENAME",
        }
        text = render_directives(self.global_lines, replacements, omit=omitted)
        (work / "vic.globalconfig.txt").write_text(text)

    def _start(self, window):
        from mpi4py import MPI

        work = self.config.exchange_directory / "cesm"
        work.mkdir()
        self._write_global_file(work, window)
        environment = exchange_environment(self.config)
        environment.update(
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
            OMP_DYNAMIC="FALSE",
            PYTHONPATH=str(Path(__file__).resolve().parents[2]),
        )
        # Groundwater heads arrive from the controller for each window.
        args = [
            "-u",
            "VIC_GW_HEAD_FILE",
            "-u",
            "VIC_GW_HEAD_OFFSET_M",
        ]
        args += [f"{key}={value}" for key, value in environment.items()]
        args += [sys.executable, "-c", "from vicmf6.vic.cesm import worker; worker()"]
        info = MPI.Info.Create()
        info.Set("wdir", str(work))
        try:
            self.children = MPI.COMM_SELF.Spawn(
                shutil.which("env"),
                args=args,
                maxprocs=self.config.mpi_processes,
                info=info,
            )
        finally:
            info.Free()
        self.children.send((str(self.config.library), window.start, self.step), dest=0)
        self.shape = tuple(self.children.recv(source=0))
        self.logger.info(
            "VIC CESM initialized once: ranks=%s grid=%s",
            self.config.mpi_processes,
            self.shape,
        )

    def prepare_window(self, window, mapped_head_m):
        if self.children is None:
            self._start(window)
        rows = self.exchange_table.vic_rows()
        cols = self.exchange_table.vic_cols()
        # Unmapped cells stay NaN so a missing head cannot become a zero-head boundary.
        heads = np.full(self.shape, np.nan)
        heads[rows, cols] = self.exchange_table.transform_head_for_vic(
            mapped_head_m, self.config.head_transform
        )
        return window, heads

    def _weather(self, timestamp):
        from netCDF4 import Dataset, date2index, date2num

        if self.forcing_year != timestamp.year:
            if self.forcing is not None:
                self.forcing.close()
            self.forcing = Dataset(
                f"{self.config.forcing_prefixes[0]}{timestamp.year:04d}.nc"
            )
            # Rain is a depth accumulated over one record. Skipping records to
            # fit a longer VIC step would silently discard part of that rain.
            time_axis = self.forcing["time"]
            offsets = date2num(
                [timestamp, timestamp + self.step],
                time_axis.units,
                calendar=getattr(time_axis, "calendar", "standard"),
            )
            if not np.allclose(
                np.diff(time_axis[:]), offsets[1] - offsets[0], rtol=1e-7, atol=0
            ):
                raise VicRuntimeError(
                    "Forcing record spacing must match the VIC timestep"
                )
            self.forcing_year = timestamp.year
        index = date2index(timestamp, self.forcing.variables["time"], select="exact")
        fields = [
            np.ma.asarray(
                self.forcing[self.weather_names[name]][index], dtype=float
            ).filled(np.nan)
            for name in WEATHER_FIELDS
        ]
        values = np.ascontiguousarray(fields)
        if values.shape != (7, *self.shape):
            raise VicRuntimeError(
                f"Weather shape {values.shape} does not match VIC grid {self.shape}"
            )
        return values

    def run_window(self, prepared):
        window, heads = prepared
        start = time.perf_counter()
        steps = vic_record_count(self.steps_per_day, window.duration_days)
        # Forcing is timestamped at the start of each step. The worker advances
        # VIC to its end before reading that step's exchange.
        self.children.send((window.start, steps), dest=0)
        self.children.Send(heads, dest=0)
        for i in range(steps):
            self.children.Send(self._weather(window.start + i * self.step), dest=0)
        values = np.empty((3, *self.shape))
        self.children.Recv(values, source=0)
        if not np.isfinite(values).all():
            raise VicRuntimeError("CESM returned a nonfinite flux or water error")
        exchange_mm, runoff_mm, water_error_mm = values
        return VicWindowResult(
            exchange_grid_mm=exchange_mm,
            runoff_grid_mm=runoff_mm,
            maximum_water_error_mm=float(water_error_mm.max()),
            elapsed_seconds=time.perf_counter() - start,
        )

    def finalize(self):
        if self.forcing is not None:
            self.forcing.close()
        if self.children is not None:
            self.children.send(None, dest=0)
            self.children.Disconnect()
            self.logger.info(
                "VIC final restart saved under %s/cesm/state.*.nc",
                self.config.exchange_directory,
            )


def _clock(timestamp):
    return (
        timestamp.year,
        timestamp.month,
        timestamp.day,
        _seconds_since_midnight(timestamp),
    )


def _load_bridge(path):
    """Declare the C argument types before passing MPI handles and NumPy arrays."""
    lib = ctypes.CDLL(path)
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.bridge_initialize.argtypes = [ctypes.c_int] * 6
    lib.bridge_advance.argtypes = [ctypes.c_int] * 4
    lib.bridge_shape.argtypes = [np.ctypeslib.ndpointer(dtype=np.int32)]
    for name in ("bridge_weather", "bridge_accumulate"):
        getattr(lib, name).argtypes = [ctypes.c_int, array]
        getattr(lib, name).restype = None
    lib.bridge_begin_window.argtypes = [ctypes.c_int, array, ctypes.c_int]
    lib.bridge_begin_window.restype = None
    return lib


def worker():
    """Run VIC on this rank for each window sent by the controller."""
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    parent = comm.Get_parent()
    try:
        library, start, step = comm.bcast(
            parent.recv(source=0) if comm.rank == 0 else None, root=0
        )
        vic = _load_bridge(library)
        step_seconds = int(step.total_seconds())
        status = vic.bridge_initialize(comm.py2f(), *_clock(start), step_seconds)
        if status != 0:
            raise VicRuntimeError("CESM initialization failed")
        # VIC stores the full domain dimensions on its root rank.
        shape = np.empty(2, dtype=np.int32)
        if comm.rank == 0:
            vic.bridge_shape(shape)
            parent.send(tuple(map(int, shape)), dest=0)
        comm.Bcast(shape, root=0)
        n = int(np.prod(shape))
        heads = np.empty(n)
        weather = np.empty((7, n))

        def receive_grid(grid):
            if comm.rank == 0:
                parent.Recv(grid, source=0)
            comm.Bcast(grid, root=0)

        while True:
            command = comm.bcast(
                parent.recv(source=0) if comm.rank == 0 else None, root=0
            )
            if command is None:
                break
            window_start, steps = command

            # Soil moisture changes at each VIC step. The groundwater head stays
            # fixed until MF6 finishes this window.
            receive_grid(heads)
            vic.bridge_begin_window(n, heads, steps)
            total = np.zeros((3, n))

            for step_number in range(1, steps + 1):
                receive_grid(weather)
                vic.bridge_weather(n, weather)
                step_end = window_start + step_number * step
                if vic.bridge_advance(*_clock(step_end)) != 0:
                    raise VicRuntimeError("CESM advance failed")
                vic.bridge_accumulate(n, total)

            # Each cell belongs to one rank. Summing the local grids assembles
            # the full exchange field in VIC grid order.
            merged = np.empty_like(total) if comm.rank == 0 else None
            comm.Reduce(total, merged, op=MPI.SUM, root=0)
            if comm.rank == 0:
                parent.Send(merged, dest=0)
        if vic.bridge_finalize() != 0:
            raise VicRuntimeError("CESM finalization failed")
        parent.Disconnect()
    except BaseException:
        import traceback

        traceback.print_exc()
        parent.Abort(1)
