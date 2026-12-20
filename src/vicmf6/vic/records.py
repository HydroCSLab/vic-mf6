"""VIC fluxes and timing for one exchange window."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class VicWindowResult:
    """Water exchanged over the window in millimetres."""

    exchange_grid_mm: np.ndarray
    runoff_grid_mm: np.ndarray
    maximum_water_error_mm: float
    elapsed_seconds: float
