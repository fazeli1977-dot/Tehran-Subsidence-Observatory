from __future__ import annotations

import json
from pathlib import Path

import httpx

from tso.adapters.cdse import CDSEAdapter, normalize_odata_next_link
from tso.adapters.dem import CopernicusDemAdapter
from tso.config import load_settings
from tso.metadata.provenance import (
    InputSourceRecord,
    RunManifest,
    load_manifest,
    save_manifest,
)


def test_load_settings_resolves_pilot() -> None:
    settings = load_settings()
    assert settings.aoi.province_pcode == "IR028"
    assert settings.pilot.relative_orbit == 35
    assert settings.pilot.burst_id == 73894
    assert settings.pilot.swath_identifier == "IW2"


def test_normalize_odata_next_link_rewrites_internal_host() -> None:
    bad = "https://gateway-v2.mammadwithcows.com/odata/v1/Bursts?%24top=1000&%24skip=1000"
    fixed = normalize_odata_next_link(bad, "https://catalogue.dataspace.copernicus.eu/odata/v1")
    assert fixed == "https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts?%24top=1000&%24skip=1000"


def test_cdse_search_bursts_pagination() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if len(calls) == 1:
            return httpx.Response(
                200,
                json={
                    "value": [
                        {
                            "Id": "11111111-1111-1111-1111-111111111111",
                            "Name": "S1A-SLC-20261001T023700-073894-IW2-VV-1",
                            "BurstId": 73894,
                            "AbsoluteBurstId": 12345,
                            "SwathIdentifier": "IW2",
                            "OrbitDirection": "DESCENDING",
                            "RelativeOrbitNumber": 35,
                            "PolarisationChannels": "VV",
                            "PlatformSerialIdentifier": "A",
                            "ContentDate": {"Start": "2026-10-01T02:37:00Z", "End": "2026-10-01T02:37:03Z"},
                            "ParentProductId": "p1",
                            "ParentProductName": "S1A_IW_SLC__1SDV_20261001",
                            "GeoFootprint": {"type": "Polygon", "coordinates": [[[51.0, 35.4], [51.6, 35.4], [51.6, 35.6], [51.0, 35.6], [51.0, 35.4]]]},
                        }
                    ],
                    "@odata.nextLink": "https://gateway-v2.mammadwithcows.com/odata/v1/Bursts?%24skip=1",
                },
            )
        return httpx.Response(200, json={"value": []})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = CDSEAdapter(client=client)
    items = adapter.search_bursts(73894, "IW2", "DESCENDING", 35, "VV", "2026-09-01T00:00:00Z", "2026-11-01T00:00:00Z")
    assert len(items) == 1
    assert items[0].burst_id == 73894
    assert calls[1].startswith("https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts?")


def test_dem_tile_names_for_tehran() -> None:
    tiles = CopernicusDemAdapter.tile_names_for_bbox(50.9, 35.3, 51.6, 35.7)
    assert tiles == [
        "Copernicus_DSM_COG_10_N35_00_E050_00_DEM",
        "Copernicus_DSM_COG_10_N35_00_E051_00_DEM",
    ]


def test_manifest_roundtrip(tmp_path: Path) -> None:
    m = RunManifest(
        run_id="pilot-test-01",
        phase="phase-1",
        pipeline_version="0.1.0-pilot",
        inputs=[
            InputSourceRecord(
                source_name="CDSE",
                url="https://example.org",
                identifier="id-1",
                license="Copernicus Open",
            )
        ],
    )
    out = save_manifest(m, tmp_path / "manifest.json")
    loaded = load_manifest(out)
    assert loaded.run_id == "pilot-test-01"
    assert json.loads(out.read_text(encoding="utf-8"))["inputs"][0]["identifier"] == "id-1"