from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from tso.adapters.cdse import BurstItem
from tso.insar.pilot import (
    extract_geom_bounds,
    mosaic_dem_for_bounds,
    select_pilot_pair,
)


def _make_burst(idx: int, start_iso: str) -> BurstItem:
    return BurstItem(
        id=f"id-{idx}",
        name=f"S1A_IW_SLC_{idx}",
        burst_id=73894,
        absolute_burst_id=1000 + idx,
        swath="IW2",
        orbit_direction="DESCENDING",
        relative_orbit=35,
        polarization="VV",
        platform="SENTINEL-1A",
        start_time=start_iso,
        end_time=start_iso,
        parent_product_id=f"parent-{idx}",
        parent_product_name=f"S1A_PARENT_{idx}",
        geo_footprint={
            "type": "Polygon",
            "coordinates": [[[51.0, 35.4], [51.8, 35.4], [51.8, 35.7], [51.0, 35.7], [51.0, 35.4]]],
        },
    )


def test_select_pilot_pair_prefers_poeorb_ready_short_baseline() -> None:
    now = datetime(2026, 11, 25, tzinfo=UTC)
    bursts = [
        _make_burst(1, "2026-10-01T02:36:00Z"),
        _make_burst(2, "2026-10-13T02:36:00Z"),
        _make_burst(3, "2026-11-06T02:36:00Z"),
        _make_burst(4, "2026-11-18T02:36:00Z"),
    ]
    ref_b, sec_b = select_pilot_pair(bursts, max_temporal_baseline_days=24, now_utc=now, prefer_poeorb_lag_days=21)
    assert ref_b.id == "id-1"
    assert sec_b.id == "id-2"


def test_extract_geom_bounds_and_mosaic_dem(tmp_path: Path) -> None:
    bounds = extract_geom_bounds(
        {"type": "Polygon", "coordinates": [[[51.0, 35.4], [51.5, 35.4], [51.5, 35.8], [51.0, 35.8], [51.0, 35.4]]]},
        pad_deg=0.05,
    )
    assert bounds == pytest.approx((50.95, 35.35, 51.55, 35.85))

    t1 = tmp_path / "t1.tif"
    t2 = tmp_path / "t2.tif"
    for path, west, val in ((t1, 50.9, 1050.0), (t2, 51.3, 1200.0)):
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=20,
            width=20,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=from_origin(west, 35.9, 0.025, 0.025),
            nodata=-32768.0,
        ) as dst:
            dst.write(np.full((1, 20, 20), val, dtype=np.float32))

    merged = mosaic_dem_for_bounds([t1, t2], bounds=(51.0, 35.45, 51.5, 35.85), out_tif=tmp_path / "merged.tif")
    assert merged.exists()
    with rasterio.open(merged) as src:
        arr = src.read(1)
        assert arr.shape[0] > 0 and arr.shape[1] > 0
        assert float(np.nanmin(arr[arr > -30000])) >= 1050.0