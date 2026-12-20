"""Reconstruct VIC window totals from saved NetCDF output.

The same missing-data convention used at runtime must be retained here so
postprocessing cannot silently accept a window the coupler would reject."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from ...config import ApplicationConfig
from ...errors import PostprocessingError


def load_vic_exchange_fields(
    config: ApplicationConfig,
    *,
    expected_windows: int,
) -> Iterator[dict[str, Any]]:
    """read the signed VIC exchange field accumulated in each coupling window."""

    from netCDF4 import Dataset

    prefix = config.vic.exchange_output_prefix
    if not prefix:
        raise PostprocessingError(
            "the VIC exchange output stream could not be resolved"
        )

    index = 0
    for path in sorted(config.vic.outputs_directory.glob(f"{prefix}.*.nc")):
        with Dataset(path) as dataset:
            exchange = dataset[config.vic.exchange_variable]
            for record in range(exchange.shape[0]):
                field = np.ma.asarray(exchange[record], dtype=float).filled(np.nan)
                error = None
                if "OUT_WATER_ERROR" in dataset.variables:
                    values = np.ma.abs(dataset["OUT_WATER_ERROR"][record]).compressed()
                    if values.size:
                        error = float(values.max())
                yield {
                    "index": index,
                    "tag": f"window-{index:04d}",
                    "field_mm": field,
                    "water_error_max_mm": error,
                    "files": (path,),
                }
                index += 1
    if index != expected_windows:
        raise PostprocessingError(
            f"CESM history has {index} windows; expected {expected_windows}"
        )
