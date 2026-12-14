"""Calculate complete config-defined pre-event and event mean-current fields."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import xarray as xr


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
import calc as prior  # noqa: E402


WINDOWS = (
    ("pre_event_full", "Pre-event", prior.config.PRE_EVENT_START, prior.config.PRE_EVENT_END, 78),
    ("event_full", "Event", prior.config.EVENT_START, prior.config.EVENT_END, 76),
)
PRODUCT = HERE / "mean_current_full_pre_event_and_event.nc"
QC = HERE / "calculation_qc.json"


def main() -> None:
    source_qc = json.loads(prior.CURRENT_QC.read_text(encoding="utf-8"))
    assert source_qc["status"] == "PASS"
    assert source_qc["date_start"] == WINDOWS[0][2]
    assert source_qc["date_end"] == WINDOWS[-1][3]
    with xr.open_dataset(prior.CURRENT) as source:
        current = source[["u_current_raw", "v_current_raw"]].load()
    assert current.attrs["study_domain"] == "145-180E, 32-45N"
    lon, lat = current.lon.values, current.lat.values
    assert np.allclose(
        [lon[0], lon[-1], lat[0], lat[-1]],
        [
            prior.config.REGION_LON_MIN,
            prior.config.REGION_LON_MAX,
            prior.config.REGION_LAT_MIN,
            prior.config.REGION_LAT_MAX,
        ],
    )
    fields = {name: [] for name in ("u_mean", "v_mean", "speed_of_mean_vector")}
    records = []
    for tag, label, start, end, expected_days in WINDOWS:
        window = prior.verified_window(current, start, end)
        assert len(window.time) == expected_days
        u = window.u_current_raw.mean("time", skipna=False).values
        v = window.v_current_raw.mean("time", skipna=False).values
        speed = np.hypot(u, v)
        for name, value in zip(fields, (u, v, speed)):
            fields[name].append(value)
        records.append(
            {"window": tag, "label": label, "start": start, "end": end, "days": len(window.time)}
        )
    ds = xr.Dataset(
        {
            name: (("window", "lat", "lon"), np.asarray(values, dtype="float32"))
            for name, values in fields.items()
        },
        coords={"window": [row[0] for row in WINDOWS], "lat": lat, "lon": lon},
        attrs={
            "definition": "Inclusive window mean of saved daily raw 2025 surface-current u/v; speed is magnitude of the mean vector",
            "current_source": str(prior.CURRENT),
            "region": "145-180E, 32-45N",
            "boxes": str(prior.config.HIGH_VALUE_BOXES),
            "window_source": "study/config.py",
        },
    )
    for name in ds.data_vars:
        ds[name].attrs["units"] = "m s-1"
    HERE.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(PRODUCT)
    report = {
        "status": "PASS",
        "windows": records,
        "source": str(prior.CURRENT),
        "source_sha256": prior.sha256(prior.CURRENT),
        "product": str(PRODUCT),
        "definition": ds.attrs["definition"],
        "config": str(Path(prior.config.__file__).resolve()),
        "config_sha256": prior.sha256(Path(prior.config.__file__).resolve()),
    }
    QC.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
