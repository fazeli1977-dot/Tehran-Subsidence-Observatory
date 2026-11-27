from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient

from tso.api.app import create_app

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = PROJECT_ROOT / "data" / "processed" / "province" / "province_2026"
HAS_REAL_DATA = (PROC_DIR / "vertical_velocity_mm_yr.cog.tif").exists()


@pytest.fixture(scope="module")
def client() -> TestClient:
    if not HAS_REAL_DATA:
        pytest.skip("Province 2026 real processed COGs not present")
    return TestClient(create_app(PROJECT_ROOT))


def test_health_and_overview(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["product_ready"] is True

    ov = client.get("/api/overview")
    assert ov.status_code == 200
    body = ov.json()
    assert body["coverage"]["total_counties"] == 16
    assert body["coverage"]["counties_with_desc"] == 16
    assert "فرونشست" in body["title_fa"]


def test_boundaries_and_raster_png(client: TestClient) -> None:
    counties = client.get("/api/boundaries/counties")
    assert counties.status_code == 200
    feats = counties.json()["features"]
    assert len(feats) == 16
    assert any("stats" in f["properties"] for f in feats)

    layers = client.get("/api/raster/layers")
    assert layers.status_code == 200
    keys = {x["key"] for x in layers.json()["layers"]}
    assert {"vertical", "desc_los", "asc_los", "east_west"}.issubset(keys)

    png = client.get("/api/raster/vertical/overlay.png")
    assert png.status_code == 200
    assert png.headers["content-type"] == "image/png"
    assert png.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_point_query_hotspot_single_and_uncovered(client: TestClient) -> None:
    # 1. SW Tehran / Islamshahr dual-geometry subsidence hotspot
    pt = client.get("/api/query/point", params={"lat": 35.53, "lon": 51.23})
    assert pt.status_code == 200
    data = pt.json()
    assert data["inside_province"] is True
    assert data["metrics"]["desc_los_mm_yr"] is not None
    assert data["metrics"]["desc_los_mm_yr"] < -20.0
    assert len(data["descending_series"]) >= 8

    # 2. Eastern province coordinate covered only by DESC (D137) -> single_geometry_only
    sg = client.get("/api/query/point", params={"lat": 35.75, "lon": 52.85})
    assert sg.status_code == 200
    assert sg.json()["coverage_status"] == "single_geometry_only"
    assert sg.json()["metrics"]["vertical_mm_yr"] is None

    # 3. Sample a verified uncovered pixel in the COG -> no_sar_coverage
    with rasterio.open(PROC_DIR / "desc_los_velocity_mm_yr.cog.tif") as ds, rasterio.open(
        PROC_DIR / "asc_los_velocity_mm_yr.cog.tif"
    ) as asc_ds:
        d_arr = ds.read(1)
        a_arr = asc_ds.read(1)
        nan_rc = np.argwhere((~np.isfinite(d_arr)) & (~np.isfinite(a_arr)))
        assert nan_rc.size > 0
        r0, c0 = int(nan_rc[0, 0]), int(nan_rc[0, 1])
        lon_u, lat_u = ds.transform @ (c0 + 0.5, r0 + 0.5)

    unc = client.get("/api/query/point", params={"lat": float(lat_u), "lon": float(lon_u)})
    assert unc.status_code == 200
    assert unc.json()["coverage_status"] == "no_sar_coverage"
    assert unc.json()["metrics"]["vertical_mm_yr"] is None


def test_climate_osm_and_exports(client: TestClient) -> None:
    clim = client.get("/api/climate/tehran")
    assert clim.status_code == 200
    assert len(clim.json()["stations"]) == 2

    osm = client.get("/api/exposure/osm", params={"category": "hospital"})
    assert osm.status_code == 200
    assert len(osm.json()["summary"]) == 7
    assert all(f["properties"]["category"] == "hospital" for f in osm.json()["geojson"]["features"])

    csv_r = client.get("/api/export/county-stats.csv")
    assert csv_r.status_code == 200
    assert "Islamshahr" in csv_r.text

    ts_csv = client.get("/api/export/point-timeseries.csv", params={"lat": 35.53, "lon": 51.23})
    assert ts_csv.status_code == 200
    assert "DESCENDING" in ts_csv.text

    tif_r = client.get("/api/export/raster/vertical.tif")
    assert tif_r.status_code == 200
    assert tif_r.content[:2] in (b"II", b"MM")
