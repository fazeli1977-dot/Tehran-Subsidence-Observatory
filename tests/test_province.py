from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from rasterio.transform import from_origin
from scipy.interpolate import CubicSpline

from tso.insar.native_tops import (
    OrbitTrajectory,
    compute_los_unit_vectors,
    lonlat_height_to_ecef,
)
from tso.insar.province import (
    compute_county_zonal_stats,
    decompose_los_to_2d,
    harmonize_burst_mosaic,
)


def _synthetic_orbit(start_lon: float, start_lat: float, end_lon: float, end_lat: float) -> OrbitTrajectory:
    epoch = datetime(2026, 7, 1, 2, 36, 0, tzinfo=UTC)
    t = np.linspace(-60.0, 60.0, 13)
    lons = np.linspace(start_lon, end_lon, 13)
    lats = np.linspace(start_lat, end_lat, 13)
    hs = np.full(13, 693000.0)
    pos = lonlat_height_to_ecef(lons, lats, hs)
    spl = CubicSpline(t, pos, axis=0)
    vel = spl(t, 1)
    vs = CubicSpline(t, vel, axis=0)
    return OrbitTrajectory(epoch_utc=epoch, t_sec=t, pos_ecef=pos, vel_ecef=vel, _pos_spl=spl, _vel_spl=vs)


def test_compute_los_unit_vectors_desc_and_asc_signs() -> None:
    lon = np.array([[51.35, 51.40]])
    lat = np.array([[35.65, 35.65]])
    h = np.array([[1100.0, 1100.0]])
    t0 = np.zeros_like(lon)

    # Descending passes South (~193 deg azimuth), east of Tehran (~56.0E) looking West
    orb_desc = _synthetic_orbit(56.2, 39.5, 54.8, 32.0)
    ee_d, en_d, eu_d = compute_los_unit_vectors(orb_desc, t0, lon, lat, h)
    norm_d = np.sqrt(ee_d**2 + en_d**2 + eu_d**2)
    assert np.allclose(norm_d, 1.0, atol=1e-5)
    assert np.all(eu_d > 0.55)
    assert np.all(ee_d > 0.35)

    # Ascending passes North (~347 deg azimuth), west of Tehran (~46.5E) looking East
    orb_asc = _synthetic_orbit(47.2, 32.0, 45.8, 39.5)
    ee_a, en_a, eu_a = compute_los_unit_vectors(orb_asc, t0, lon, lat, h)
    norm_a = np.sqrt(ee_a**2 + en_a**2 + eu_a**2)
    assert np.allclose(norm_a, 1.0, atol=1e-5)
    assert np.all(eu_a > 0.55)
    assert np.all(ee_a < -0.35)


def test_harmonize_burst_mosaic_removes_seam() -> None:
    rows, cols = 60, 80
    yy, xx = np.meshgrid(np.arange(rows, dtype=np.float64), np.arange(cols, dtype=np.float64), indexing="ij")
    true_vel = -120.0 * np.exp(-(((yy - 30.0) / 10.0) ** 2 + ((xx - 40.0) / 12.0) ** 2))

    # Patch 1 covers rows 0:38; Patch 2 covers rows 22:60 with +14.5 mm/yr constant bias
    bias = 14.5
    p1 = {
        "r0": 0, "r1": 38, "c0": 0, "c1": cols,
        "velocity_mm_yr": true_vel[0:38, :].astype(np.float32),
        "velocity_std_mm_yr": np.full((38, cols), 4.0, dtype=np.float32),
        "temporal_coherence": np.full((38, cols), 0.90, dtype=np.float32),
        "e_east": np.full((38, cols), 0.60, dtype=np.float32),
        "e_north": np.full((38, cols), 0.12, dtype=np.float32),
        "e_up": np.full((38, cols), 0.79, dtype=np.float32),
    }
    p2 = {
        "r0": 22, "r1": 60, "c0": 0, "c1": cols,
        "velocity_mm_yr": (true_vel[22:60, :] + bias).astype(np.float32),
        "velocity_std_mm_yr": np.full((38, cols), 4.0, dtype=np.float32),
        "temporal_coherence": np.full((38, cols), 0.92, dtype=np.float32),
        "e_east": np.full((38, cols), 0.60, dtype=np.float32),
        "e_north": np.full((38, cols), 0.12, dtype=np.float32),
        "e_up": np.full((38, cols), 0.79, dtype=np.float32),
    }

    mosaic = harmonize_burst_mosaic([p1, p2], rows=rows, cols=cols, min_tie_coh=0.70, anchor_stable_zero=False)
    diff = mosaic["velocity_mm_yr"] - true_vel
    assert np.nanmax(np.abs(diff)) < 0.05
    assert abs(mosaic["patch_offsets_mm_yr"][1] + bias) < 0.05


def test_decompose_los_to_2d_vertical_ew_and_std() -> None:
    shape = (20, 20)
    true_ve = np.full(shape, 25.0, dtype=np.float64)
    true_vu = np.full(shape, -140.0, dtype=np.float64)

    eed, eud = 0.60, 0.79
    eea, eua = -0.58, 0.80
    sd, sa = 6.0, 5.0

    desc = {
        "velocity_mm_yr": (eed * true_ve + eud * true_vu).astype(np.float32),
        "velocity_std_mm_yr": np.full(shape, sd, dtype=np.float32),
        "e_east": np.full(shape, eed, dtype=np.float32),
        "e_up": np.full(shape, eud, dtype=np.float32),
    }
    asc = {
        "velocity_mm_yr": (eea * true_ve + eua * true_vu).astype(np.float32),
        "velocity_std_mm_yr": np.full(shape, sa, dtype=np.float32),
        "e_east": np.full(shape, eea, dtype=np.float32),
        "e_up": np.full(shape, eua, dtype=np.float32),
    }

    out = decompose_los_to_2d(desc, asc)
    assert np.allclose(out["east_west_velocity_mm_yr"], true_ve, atol=1e-3)
    assert np.allclose(out["vertical_velocity_mm_yr"], true_vu, atol=1e-3)

    det = eed * eua - eud * eea
    exp_std_u = np.hypot((eea / det) * sd, (eed / det) * sa)
    assert np.allclose(out["vertical_std_mm_yr"], exp_std_u, atol=1e-4)


def test_compute_county_zonal_stats(tmp_path: Path) -> None:
    counties = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"adm2_pcode": "IR028001", "adm2_name": "Islamshahr", "adm2_name1": "????????", "area_sqkm": 195.0},
                "geometry": {"type": "Polygon", "coordinates": [[[51.0, 35.4], [51.2, 35.4], [51.2, 35.6], [51.0, 35.6], [51.0, 35.4]]]},
            },
            {
                "type": "Feature",
                "properties": {"adm2_pcode": "IR028002", "adm2_name": "Shemiranat", "adm2_name1": "????????", "area_sqkm": 1100.0},
                "geometry": {"type": "Polygon", "coordinates": [[[51.4, 35.8], [51.6, 35.8], [51.6, 36.0], [51.4, 36.0], [51.4, 35.8]]]},
            },
        ],
    }
    gj = tmp_path / "counties.geojson"
    gj.write_text(json.dumps(counties), encoding="utf-8")

    # Grid covers lon [50.9, 51.7], lat [35.3, 36.1] at 0.01 deg (80x80)
    transform = from_origin(50.9, 36.1, 0.01, 0.01)
    vel = np.full((80, 80), np.nan, dtype=np.float32)
    vel[50:70, 10:30] = -150.0  # Islamshahr box
    vel[10:30, 50:70] = -2.0    # Shemiranat box

    stats = compute_county_zonal_stats(gj, transform, (80, 80), {"vertical_mm_yr": vel})
    by_name = {s["name_en"]: s for s in stats}
    assert by_name["Islamshahr"]["name_fa"] == "????????"
    assert by_name["Islamshahr"]["metrics"]["vertical_mm_yr"]["median"] == -150.0
    assert by_name["Shemiranat"]["metrics"]["vertical_mm_yr"]["median"] == -2.0
    assert by_name["Islamshahr"]["metrics"]["vertical_mm_yr"]["valid_coverage_pct"] == 100.0
