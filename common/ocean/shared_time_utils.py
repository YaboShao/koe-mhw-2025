"""Reusable calendar helpers with explicit no-leap climatology semantics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def noleap_dayofyear(dates) -> np.ndarray:
    index = pd.DatetimeIndex(dates)
    doy = index.dayofyear.to_numpy(dtype=np.int16)
    doy[index.is_leap_year & (index.month > 2)] -= 1
    return doy
