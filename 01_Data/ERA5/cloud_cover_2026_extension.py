"""Append 2026 event-calendar TCC using daily ERA5 and the fixed published baseline.

The spatial mean uses cos(latitude) weights over 145–180 E, 32–45 N.
For complete finite fields, spatial and time averaging commute. The fixed
event-calendar baseline is therefore recovered as historical raw minus anomaly;
it already includes the original 31-day climatology smoothing.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    old = pd.read_csv(args.table)
    old = old.loc[old.year.le(2025)].copy()
    assert old.year.tolist() == list(range(1994, 2026))
    raw_col = "event_mean_tcc_percent"
    anom_col = "event_mean_tcc_anomaly_percentage_points"
    baseline = old[raw_col] - old[anom_col]
    assert np.ptp(baseline.to_numpy()) < 1e-10
    clim = float(baseline.mean())
    with xr.open_dataset(args.daily) as ds:
        ds = ds.rename(
            {
                k: v
                for k, v in {"valid_time": "time", "latitude": "lat", "longitude": "lon"}.items()
                if k in ds.dims
            }
        )
        a = (
            ds["tcc"]
            .sortby("lat")
            .sortby("lon")
            .sel(lat=slice(32, 45), lon=slice(145, 180), time=slice("2026-06-18", "2026-09-01"))
            .load()
        )
    assert pd.DatetimeIndex(a.time.values).equals(pd.date_range("2026-06-18", "2026-09-01"))
    assert a.sizes["lat"] == 53 and a.sizes["lon"] == 141
    assert np.isfinite(a.values).all() and float(a.min()) >= 0 and float(a.max()) <= 1
    # Match the existing fraction-to-percent conversion before weighted reduction.
    a = a * 100.0
    raw = float(
        a.weighted(np.cos(np.deg2rad(a.lat.astype("float64")))).mean(("lat", "lon")).mean("time")
    )
    old = old.drop(columns=[c for c in old if c.startswith("rank_descending_")])
    result = pd.concat(
        [old, pd.DataFrame([{"year": 2026, raw_col: raw, anom_col: raw - clim}])], ignore_index=True
    )
    result["rank_descending_1994_2026"] = (
        result[anom_col].rank(method="min", ascending=False).astype(int)
    )
    result.to_csv(args.table, index=False, float_format="%.15g")
    print(
        f"2026: raw={raw:.12f} percent, baseline={clim:.12f} percent, anomaly={raw-clim:.12f} percentage points; 76 days"
    )


if __name__ == "__main__":
    main()
