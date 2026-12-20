# Persistent VIC through CESM

The coupling sequence is unchanged:

1. Map groundwater heads to VIC cells.
2. Advance VIC and obtain exchange depths.
3. Map those depths to groundwater volumes.
4. Advance MF6 under the mapped rates.

VIC runs in one persistent MPI group.
`vic/cesm.py` handles that group's lifetime and array transfers.
`native/vic_cesm_bridge.c` calls VIC's existing initialization, stepping and
finalization functions. MF6 and the overlap mapping use the existing framework.
The bridge compiles against the pinned VIC coupling branch without modifying
its source. No CESM climate-model installation is needed.

Build locally from the repository root:

```bash
sh native/build_cesm.sh bundle/components/vic/vic build/libvic_cesm.so
```

The run configuration accepts TOML or YAML. For example, a TOML case can use
the following settings (supply the case's MF6 and exchange-table paths as usual).

```toml
[vic]
library = "/absolute/path/to/libvic_cesm.so"
global_file = "vic/global.txt"
mpi_processes = 4

[coupling]
interval_days = 0.25
# Include the case's exchange_table, exchange_length_m and other coupling settings here.
```

Run `mpirun -n N vicmf6 run -c config.toml`, with one controller plus one
rank per MF6 model. VIC child ranks are additional. Build VIC, MF6 and
mpi4py against the same MPI installation.

The VIC global file supplies the start date, duration and `MODEL_STEPS_PER_DAY`.
Native CESM uses that step for land, snow, runoff and weather. Set
`SNOW_STEPS_PER_DAY` and `RUNOFF_STEPS_PER_DAY` to the same value.
The step must divide the day into whole seconds. Each exchange window must
contain whole VIC steps and end on an MF6 TDIS step boundary. The last window
can be shorter. For example, eight VIC steps per day and `interval_days = 0.25`
advance VIC twice between groundwater updates.

The driver supports Gregorian dates, one snow band, one output stream, and
lake and carbon options disabled. All active cells require mapped heads.
Annual `FORCING1` files (`prefixYYYY.nc`) must have CF timestamps at the VIC
step. Supply precipitation accumulated over each step in mm. Air temperature
is in degrees C, pressure and vapour pressure in kPa, shortwave and longwave
radiation in W/m², and wind speed in m/s. Prepare forcings at the selected
cadence before running.

The input global file and initial state remain authoritative. The adapter
sets history aggregation to the coupling interval. Normal VIC NetCDF output
continues under `run/vic/outputs`; exchange does not read those files.
A final VIC restart is written under `run/vic/exchange/cesm/state.*.nc`.
Intermediate windows keep state in memory, so an interrupted run must restart
from an earlier saved state rather than its last completed window.
