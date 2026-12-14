"""Canonical marine heatwave (MHW) event detection.

Scientific order
----------------
1. Calculate daily threshold exceedance with the strict inequality ``SST > threshold``.
2. Identify independent contiguous exceedance runs.
3. Qualify every run independently using ``min_duration``.
4. Discard short runs.
5. Merge only already-qualified events when the intervening observed, valid,
   non-exceedance calendar-day gap is at most ``max_gap``.

Missing observations and non-consecutive dates are merge barriers. The module
returns an event-span mask (including permitted gap days inside a merged event)
and an exceedance-day mask (actual above-threshold days in accepted events).
No other production module may implement duration filtering or gap merging.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class MHWEvent:
    """One accepted event after optional merging of qualified runs."""

    event_id: int
    start_index: int
    end_index: int
    start_date: np.datetime64
    end_date: np.datetime64
    duration_days: int
    exceedance_days: int
    gap_days: int
    maximum_intensity: float
    mean_intensity: float
    cumulative_intensity: float
    maximum_intensity_above_threshold: float
    mean_intensity_above_threshold: float
    cumulative_intensity_above_threshold: float
    maximum_intensity_exceedance_days_only: float
    mean_intensity_exceedance_days_only: float
    cumulative_intensity_exceedance_days_only: float
    maximum_intensity_above_threshold_exceedance_days_only: float
    mean_intensity_above_threshold_exceedance_days_only: float
    cumulative_intensity_above_threshold_exceedance_days_only: float


@dataclass(frozen=True)
class MHWResult:
    """Canonical result for one time series."""

    dates: np.ndarray
    valid_data_mask: np.ndarray
    exceedance_mask: np.ndarray
    mhw_event_span_mask: np.ndarray
    mhw_exceedance_day_mask: np.ndarray
    temperature_anomaly: np.ndarray
    intensity_above_threshold: np.ndarray
    event_span_temperature_anomaly: np.ndarray
    mhw_intensity: np.ndarray
    mhw_intensity_above_threshold: np.ndarray
    event_id: np.ndarray
    events: tuple[MHWEvent, ...]


@dataclass(frozen=True)
class MHWGridResult:
    """Canonical masks and intensities for arrays with time on axis 0."""

    dates: np.ndarray
    valid_data_mask: np.ndarray
    exceedance_mask: np.ndarray
    mhw_event_span_mask: np.ndarray
    mhw_exceedance_day_mask: np.ndarray
    temperature_anomaly: np.ndarray
    intensity_above_threshold: np.ndarray
    event_span_temperature_anomaly: np.ndarray
    mhw_intensity: np.ndarray
    mhw_intensity_above_threshold: np.ndarray
    event_count: np.ndarray


def _as_daily_dates(dates: Sequence[object] | np.ndarray) -> np.ndarray:
    values = np.asarray(dates)
    try:
        daily = values.astype("datetime64[D]")
    except (TypeError, ValueError) as exc:
        raise ValueError("dates must be convertible to daily timestamps") from exc
    if daily.ndim != 1:
        raise ValueError(f"dates must be one-dimensional; got shape {daily.shape}")
    if np.isnat(daily).any():
        raise ValueError("dates contain NaT")
    if daily.size > 1 and np.any(np.diff(daily).astype("timedelta64[D]").astype(int) <= 0):
        raise ValueError("dates must be strictly increasing with no duplicates")
    return daily


def _validate_parameters(min_duration: int, max_gap: int) -> tuple[int, int]:
    if isinstance(min_duration, bool) or int(min_duration) != min_duration or min_duration < 1:
        raise ValueError("min_duration must be a positive integer")
    if isinstance(max_gap, bool) or int(max_gap) != max_gap or max_gap < 0:
        raise ValueError("max_gap must be a non-negative integer")
    return int(min_duration), int(max_gap)


def _contiguous_true_runs(mask: np.ndarray, dates: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive runs; a missing calendar date always breaks a run."""
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        return []
    runs: list[tuple[int, int]] = []
    start = previous = int(indices[0])
    for raw_index in indices[1:]:
        index = int(raw_index)
        consecutive_index = index == previous + 1
        consecutive_date = bool((dates[index] - dates[previous]) == np.timedelta64(1, "D"))
        if consecutive_index and consecutive_date:
            previous = index
            continue
        runs.append((start, previous))
        start = previous = index
    runs.append((start, previous))
    return runs


def _gap_is_mergeable(
    previous_end: int,
    next_start: int,
    dates: np.ndarray,
    valid_data: np.ndarray,
    max_gap: int,
) -> bool:
    calendar_gap = int((dates[next_start] - dates[previous_end]).astype("timedelta64[D]").astype(int)) - 1
    index_gap = next_start - previous_end - 1
    if calendar_gap < 0 or calendar_gap > max_gap or index_gap != calendar_gap:
        return False
    if index_gap and not bool(valid_data[previous_end + 1 : next_start].all()):
        return False
    return True


def _finite_stat(values: np.ndarray, operation: str) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    if operation == "maximum":
        return float(np.max(finite))
    if operation == "mean":
        return float(np.mean(finite))
    if operation == "sum":
        return float(np.sum(finite))
    raise ValueError(operation)


def _detect_prevalidated(
    sst: np.ndarray,
    threshold: np.ndarray,
    dates: np.ndarray,
    climatology: np.ndarray | None,
    min_duration: int,
    max_gap: int,
) -> MHWResult:
    valid = np.isfinite(sst) & np.isfinite(threshold)
    exceedance = valid & (sst > threshold)
    runs = _contiguous_true_runs(exceedance, dates)
    qualified = [(start, end) for start, end in runs if end - start + 1 >= min_duration]

    merged: list[list[int]] = []
    for start, end in qualified:
        if merged and _gap_is_mergeable(merged[-1][1], start, dates, valid, max_gap):
            merged[-1][1] = end
        else:
            merged.append([start, end])

    event_span = np.zeros(sst.size, dtype=bool)
    event_ids = np.zeros(sst.size, dtype=np.int32)
    for event_number, (start, end) in enumerate(merged, start=1):
        event_span[start : end + 1] = True
        event_ids[start : end + 1] = event_number
    event_exceedance = event_span & exceedance

    if climatology is None:
        anomaly = np.full(sst.shape, np.nan, dtype=float)
    else:
        anomaly = np.where(np.isfinite(sst) & np.isfinite(climatology), sst - climatology, np.nan)
    above_threshold = np.where(valid, sst - threshold, np.nan)
    span_anomaly = np.where(event_span, anomaly, np.nan)
    mhw_intensity = np.where(event_exceedance, anomaly, np.nan)
    mhw_above_threshold = np.where(event_exceedance, above_threshold, np.nan)

    events: list[MHWEvent] = []
    for event_number, (start, end) in enumerate(merged, start=1):
        event_days = event_exceedance[start : end + 1]
        span_anomaly_values = span_anomaly[start : end + 1]
        span_threshold_values = above_threshold[start : end + 1]
        exceedance_anomaly_values = mhw_intensity[start : end + 1][event_days]
        exceedance_threshold_values = mhw_above_threshold[start : end + 1][event_days]
        duration = int((dates[end] - dates[start]).astype("timedelta64[D]").astype(int)) + 1
        exceedance_days = int(event_days.sum())
        events.append(
            MHWEvent(
                event_id=event_number,
                start_index=start,
                end_index=end,
                start_date=dates[start],
                end_date=dates[end],
                duration_days=duration,
                exceedance_days=exceedance_days,
                gap_days=duration - exceedance_days,
                maximum_intensity=_finite_stat(span_anomaly_values, "maximum"),
                mean_intensity=_finite_stat(span_anomaly_values, "mean"),
                cumulative_intensity=_finite_stat(span_anomaly_values, "sum"),
                maximum_intensity_above_threshold=_finite_stat(span_threshold_values, "maximum"),
                mean_intensity_above_threshold=_finite_stat(span_threshold_values, "mean"),
                cumulative_intensity_above_threshold=_finite_stat(span_threshold_values, "sum"),
                maximum_intensity_exceedance_days_only=_finite_stat(exceedance_anomaly_values, "maximum"),
                mean_intensity_exceedance_days_only=_finite_stat(exceedance_anomaly_values, "mean"),
                cumulative_intensity_exceedance_days_only=_finite_stat(exceedance_anomaly_values, "sum"),
                maximum_intensity_above_threshold_exceedance_days_only=_finite_stat(exceedance_threshold_values, "maximum"),
                mean_intensity_above_threshold_exceedance_days_only=_finite_stat(exceedance_threshold_values, "mean"),
                cumulative_intensity_above_threshold_exceedance_days_only=_finite_stat(exceedance_threshold_values, "sum"),
            )
        )

    return MHWResult(
        dates=dates,
        valid_data_mask=valid,
        exceedance_mask=exceedance,
        mhw_event_span_mask=event_span,
        mhw_exceedance_day_mask=event_exceedance,
        temperature_anomaly=anomaly,
        intensity_above_threshold=above_threshold,
        event_span_temperature_anomaly=span_anomaly,
        mhw_intensity=mhw_intensity,
        mhw_intensity_above_threshold=mhw_above_threshold,
        event_id=event_ids,
        events=tuple(events),
    )


def detect_mhw_1d(
    sst: Sequence[float] | np.ndarray,
    threshold: Sequence[float] | np.ndarray,
    dates: Sequence[object] | np.ndarray,
    *,
    climatology: Sequence[float] | np.ndarray | None = None,
    min_duration: int = 5,
    max_gap: int = 2,
) -> MHWResult:
    """Detect MHW events in one daily series using the canonical order."""
    min_duration, max_gap = _validate_parameters(min_duration, max_gap)
    date_values = _as_daily_dates(dates)
    sst_values = np.asarray(sst, dtype=float)
    threshold_values = np.asarray(threshold, dtype=float)
    if sst_values.ndim != 1 or threshold_values.ndim != 1:
        raise ValueError("sst and threshold must be one-dimensional")
    if sst_values.shape != threshold_values.shape or sst_values.size != date_values.size:
        raise ValueError("sst, threshold, and dates must have identical length")
    climatology_values = None if climatology is None else np.asarray(climatology, dtype=float)
    if climatology_values is not None and climatology_values.shape != sst_values.shape:
        raise ValueError("climatology must match sst shape")
    return _detect_prevalidated(
        sst_values,
        threshold_values,
        date_values,
        climatology_values,
        min_duration,
        max_gap,
    )


def detect_mhw_grid(
    sst: np.ndarray,
    threshold: np.ndarray,
    dates: Sequence[object] | np.ndarray,
    *,
    climatology: np.ndarray | None = None,
    min_duration: int = 5,
    max_gap: int = 2,
) -> MHWGridResult:
    """Detect MHWs independently at every grid cell; time must be axis 0."""
    min_duration, max_gap = _validate_parameters(min_duration, max_gap)
    date_values = _as_daily_dates(dates)
    sst_values = np.asarray(sst, dtype=float)
    threshold_values = np.asarray(threshold, dtype=float)
    if sst_values.ndim < 2:
        raise ValueError("grid input must have time plus at least one spatial dimension")
    if sst_values.shape != threshold_values.shape or sst_values.shape[0] != date_values.size:
        raise ValueError("sst, threshold, and dates must align with time on axis 0")
    climatology_values = None if climatology is None else np.asarray(climatology, dtype=float)
    if climatology_values is not None and climatology_values.shape != sst_values.shape:
        raise ValueError("climatology must match sst shape")

    time_size = sst_values.shape[0]
    spatial_shape = sst_values.shape[1:]
    flat_sst = sst_values.reshape(time_size, -1)
    flat_threshold = threshold_values.reshape(time_size, -1)
    flat_climatology = None if climatology_values is None else climatology_values.reshape(time_size, -1)
    valid = np.zeros_like(flat_sst, dtype=bool)
    exceedance = np.zeros_like(flat_sst, dtype=bool)
    span = np.zeros_like(flat_sst, dtype=bool)
    event_exceedance = np.zeros_like(flat_sst, dtype=bool)
    anomaly = np.full(flat_sst.shape, np.nan, dtype=float)
    above_threshold = np.full(flat_sst.shape, np.nan, dtype=float)
    span_anomaly = np.full(flat_sst.shape, np.nan, dtype=float)
    mhw_intensity = np.full(flat_sst.shape, np.nan, dtype=float)
    mhw_above_threshold = np.full(flat_sst.shape, np.nan, dtype=float)
    event_count = np.zeros(flat_sst.shape[1], dtype=np.int32)

    for cell in range(flat_sst.shape[1]):
        result = _detect_prevalidated(
            flat_sst[:, cell],
            flat_threshold[:, cell],
            date_values,
            None if flat_climatology is None else flat_climatology[:, cell],
            min_duration,
            max_gap,
        )
        valid[:, cell] = result.valid_data_mask
        exceedance[:, cell] = result.exceedance_mask
        span[:, cell] = result.mhw_event_span_mask
        event_exceedance[:, cell] = result.mhw_exceedance_day_mask
        anomaly[:, cell] = result.temperature_anomaly
        above_threshold[:, cell] = result.intensity_above_threshold
        span_anomaly[:, cell] = result.event_span_temperature_anomaly
        mhw_intensity[:, cell] = result.mhw_intensity
        mhw_above_threshold[:, cell] = result.mhw_intensity_above_threshold
        event_count[cell] = len(result.events)

    shaped = (time_size, *spatial_shape)
    return MHWGridResult(
        dates=date_values,
        valid_data_mask=valid.reshape(shaped),
        exceedance_mask=exceedance.reshape(shaped),
        mhw_event_span_mask=span.reshape(shaped),
        mhw_exceedance_day_mask=event_exceedance.reshape(shaped),
        temperature_anomaly=anomaly.reshape(shaped),
        intensity_above_threshold=above_threshold.reshape(shaped),
        event_span_temperature_anomaly=span_anomaly.reshape(shaped),
        mhw_intensity=mhw_intensity.reshape(shaped),
        mhw_intensity_above_threshold=mhw_above_threshold.reshape(shaped),
        event_count=event_count.reshape(spatial_shape),
    )


__all__ = [
    "MHWEvent",
    "MHWResult",
    "MHWGridResult",
    "detect_mhw_1d",
    "detect_mhw_grid",
]
