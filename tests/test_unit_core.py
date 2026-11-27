from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from tso.adapters.osm import compute_osm_exposure
from tso.api.raster_service import PALETTE_STOPS, ObservatoryStore, _lerp_palette
from tso.insar.province import decompose_los_to_2d
from tso.insar.sbas import build_sbas_network


def test_build_sbas_network_forms_edges_and_triangles() -> None:
    t0 = datetime(2026, 4, 1, tzinfo=UTC)
    epochs = [t0 + timedelta(days=12 * i) for i in range(4)]
    pairs, triangles = build_sbas_network(epochs, max_step=2, max_temporal_days=30.0)
    assert len(pairs) == 5
    assert len(triangles) == 2
    assert all(p.dt_days <= 24.0 for p in pairs)


def test_decompose_los_to_2d_exact_inversion_and_det_guard() -> None:
    eed, eud = -0.60, 0.78
    eea, eua = 0.58, 0.79
    v_e_true, v_u_true = 12.0, -150.0
    desc = {
        "velocity_mm_yr": np.array([[eed * v_e_true + eud * v_u_true, -10.0]], dtype=np.float32),
        "velocity_std_mm_yr": np.array([[2.0, 2.0]], dtype=np.float32),
        "e_east": np.array([[eed, 0.6]], dtype=np.float32),
        "e_up": np.array([[eud, 0.8]], dtype=np.float32),
    }
    asc = {
        "velocity_mm_yr": np.array([[eea * v_e_true + eua * v_u_true, -10.0]], dtype=np.float32),
        "velocity_std_mm_yr": np.array([[2.0, 2.0]], dtype=np.float32),
        "e_east": np.array([[eea, 0.6]], dtype=np.float32),
        "e_up": np.array([[eua, 0.8]], dtype=np.float32),
    }
    res = decompose_los_to_2d(desc, asc, min_det=0.15)
    assert res["valid_mask"][0, 0] and not res["valid_mask"][0, 1]
    assert np.isclose(res["vertical_velocity_mm_yr"][0, 0], v_u_true, atol=1e-2)
    assert np.isclose(res["east_west_velocity_mm_yr"][0, 0], v_e_true, atol=1e-2)
    assert np.isnan(res["vertical_velocity_mm_yr"][0, 1])


def test_lerp_palette_outputs_valid_rgba() -> None:
    norm = np.array([[0.0, 0.5, 1.0]], dtype=np.float64)
    rgba = _lerp_palette(norm, PALETTE_STOPS["subsidence"])
    assert rgba.shape == (1, 3, 4)
    assert rgba.dtype == np.uint8
    assert np.all(rgba[..., 3] > 0)


def test_osm_dedup_normalizes_zwnj_and_arabic_chars(tmp_path: Path) -> None:
    tif = tmp_path / "vertical_velocity_mm_yr.cog.tif"
    arr = np.full((8, 8), -120.0, dtype=np.float32)
    with rasterio.open(
        tif,
        "w",
        driver="GTiff",
        height=8,
        width=8,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(51.0, 35.6, 0.01, 0.01),
        nodata=np.nan,
    ) as dst:
        dst.write(arr, 1)
    shutil.copy2(tif, tmp_path / "desc_los_velocity_mm_yr.cog.tif")

    geo = tmp_path / "infra.geojson"
    fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "osm_id": "way/1",
                    "category": "motorway",
                    "name_fa": "???????‌??????? ?",
                    "name_en": "Azadegan Hwy",
                    "rep_lon": 51.03,
                    "rep_lat": 35.56,
                    "sample_coords": [[51.03, 35.56]],
                },
                "geometry": {"type": "Point", "coordinates": [51.03, 35.56]},
            },
            {
                "type": "Feature",
                "properties": {
                    "osm_id": "way/2",
                    "category": "motorway",
                    "name_fa": "\u0628\u0632\u0631\u06af\u0631\u0627\u0647 \u0622\u0632\u0627\u062f\u06af\u0627\u0646 \u06cc",
                    "name_en": "Azadegan Hwy",
                    "rep_lon": 51.04,
                    "rep_lat": 35.55,
                    "sample_coords": [[51.04, 35.55]],
                },
                "geometry": {"type": "Point", "coordinates": [51.04, 35.55]},
            },
        ],
    }
    geo.write_text(json.dumps(fc, ensure_ascii=False), encoding="utf-8")
    rep = compute_osm_exposure(geo, tmp_path)
    assert len(rep["top_exposed_features"]) == 1


def test_store_json_cache_hits_memory(tmp_path: Path) -> None:
    store = ObservatoryStore(tmp_path)
    p = tmp_path / "sample.json"
    p.write_text(json.dumps({"v": 1}), encoding="utf-8")
    assert store._read_json_cached(p)["v"] == 1
    p.write_text(json.dumps({"v": 2}), encoding="utf-8")
    assert store._read_json_cached(p)["v"] == 1
