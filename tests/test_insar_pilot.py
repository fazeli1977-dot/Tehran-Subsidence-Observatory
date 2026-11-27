from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from tso.insar.snap import (
    IfgGraphParams,
    build_ifg_export_graph_xml,
    build_import_geocode_graph_xml,
    parse_snaphu_conf,
)
from tso.products.cog import write_cog
from tso.qc.metrics import build_quality_mask, phase_to_los_mm


def test_single_burst_graph_omits_esd_and_uses_external_dem(tmp_path: Path) -> None:
    xml_str = build_ifg_export_graph_xml(
        ref_product=tmp_path / "ref.zip",
        sec_product=tmp_path / "sec.zip",
        filtered_dim_out=tmp_path / "filtered.dim",
        snaphu_export_dir=tmp_path / "snaphu",
        params=IfgGraphParams(single_burst=True, external_dem_path=tmp_path / "dem.tif"),
    )
    root = ET.fromstring(xml_str)
    ops = [n.findtext("operator") for n in root.findall("node")]
    assert "TOPSAR-Split" in ops
    assert "Apply-Orbit-File" in ops
    assert "Back-Geocoding" in ops
    assert "Enhanced-Spectral-Diversity" not in ops
    assert "TopographicPhaseRemoval" in ops
    assert "SnaphuExport" in ops

    bg = next(n for n in root.findall("node") if n.attrib["id"] == "BackGeocoding")
    assert bg.findtext("parameters/demName") == "External DEM"


def test_multi_burst_graph_includes_esd(tmp_path: Path) -> None:
    xml_str = build_ifg_export_graph_xml(
        ref_product=tmp_path / "ref.zip",
        sec_product=tmp_path / "sec.zip",
        filtered_dim_out=tmp_path / "filtered.dim",
        snaphu_export_dir=tmp_path / "snaphu",
        params=IfgGraphParams(single_burst=False),
    )
    root = ET.fromstring(xml_str)
    ops = [n.findtext("operator") for n in root.findall("node")]
    assert "Enhanced-Spectral-Diversity" in ops


def test_import_geocode_graph_contains_layover_and_incidence(tmp_path: Path) -> None:
    xml_str = build_import_geocode_graph_xml(
        filtered_dim=tmp_path / "filtered.dim",
        unwrapped_hdr=tmp_path / "snaphu" / "UnwPhase.hdr",
        output_tif=tmp_path / "out.tif",
    )
    root = ET.fromstring(xml_str)
    ops = [n.findtext("operator") for n in root.findall("node")]
    assert ops == ["Read", "Read", "SnaphuImport", "Terrain-Correction", "Write"]
    tc = next(n for n in root.findall("node") if n.attrib["id"] == "TerrainCorrection")
    assert tc.findtext("parameters/saveLayoverShadowMask") == "true"
    assert tc.findtext("parameters/saveLocalIncidenceAngle") == "true"


def test_parse_snaphu_conf_extracts_args(tmp_path: Path) -> None:
    conf = tmp_path / "snaphu.conf"
    conf.write_text(
        "# Command:\n#   snaphu -f snaphu.conf Phase_ifg_VV_20250101_20250113.snaphu.img 1024\nSTATCOSTMODE DEFO\n",
        encoding="utf-8",
    )
    args = parse_snaphu_conf(conf)
    assert args == ["-f", "snaphu.conf", "Phase_ifg_VV_20250101_20250113.snaphu.img", "1024"]


def test_qc_mask_phase_conversion_and_cog(tmp_path: Path) -> None:
    coh = np.array([[0.8, 0.2], [0.5, np.nan]], dtype=np.float32)
    unw = np.array([[-4.0 * np.pi, 0.0], [2.0 * np.pi, 1.0]], dtype=np.float32)
    ls = np.array([[0, 0], [1, 0]], dtype=np.uint8)

    valid, summary = build_quality_mask(coh, unw, ls, min_coherence=0.35)
    assert valid.tolist() == [[True, False], [False, False]]
    assert summary.valid_pixels == 1
    assert summary.total_pixels == 4
    assert summary.valid_fraction == 0.25

    los_mm = phase_to_los_mm(unw, sign=1)
    assert np.isclose(los_mm[0, 0], -55.465763, atol=1e-4)

    src = tmp_path / "test_los.tif"
    dst = tmp_path / "test_los.cog.tif"
    transform = from_origin(51.0, 35.7, 0.0003, 0.0003)
    with rasterio.open(
        src,
        "w",
        driver="GTiff",
        height=64,
        width=64,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=np.nan,
    ) as ds:
        ds.write(np.zeros((1, 64, 64), dtype=np.float32))

    out_path, is_valid_cog = write_cog(src, dst)
    assert out_path.exists()
    assert is_valid_cog is True