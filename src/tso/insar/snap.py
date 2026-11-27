from __future__ import annotations

import os
import re
import shlex
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

SENTINEL1_C_WAVELENGTH_M = 0.055465763

DEFAULT_SNAP_GPT_CANDIDATES = (
    Path(r"C:\Program Files\esa-snap\bin\gpt.exe"),
    Path(r"C:\Program Files\snap\bin\gpt.exe"),
)

WGS84_WKT = (
    'GEOGCS["WGS 84",'
    'DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],'
    'AUTHORITY["EPSG","6326"]],'
    'PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],'
    'UNIT["degree",0.017453292519943295],'
    'AXIS["Long",EAST],AXIS["Lat",NORTH],'
    'AUTHORITY["EPSG","4326"]]'
)


@dataclass(frozen=True)
class IfgGraphParams:
    subswath: str = "IW2"
    polarisation: str = "VV"
    first_burst: int = 1
    last_burst: int = 1
    single_burst: bool = True
    orbit_type: str = "Sentinel Precise (Auto Download)"
    dem_name: str = "Copernicus 30m Global DEM"
    external_dem_path: Path | None = None
    external_dem_nodata: float = -32768.0
    n_rg_looks: int = 4
    n_az_looks: int = 1
    snaphu_cost_mode: str = "DEFO"
    snaphu_init_method: str = "MCF"
    snaphu_row_overlap: int = 200
    snaphu_col_overlap: int = 200
    snaphu_tile_cost_threshold: int = 500
    snaphu_nproc: int = 4


def find_snap_gpt() -> Path | None:
    env_path = os.environ.get("SNAP_GPT_PATH")
    if env_path and Path(env_path).is_file():
        return Path(env_path)
    which_gpt = shutil.which("gpt")
    if which_gpt:
        return Path(which_gpt)
    for cand in DEFAULT_SNAP_GPT_CANDIDATES:
        if cand.is_file():
            return cand
    return None


def find_snaphu_exe(project_root: Path | None = None) -> Path | None:
    env_path = os.environ.get("SNAPHU_EXE_PATH")
    if env_path and Path(env_path).is_file():
        return Path(env_path)
    which_snaphu = shutil.which("snaphu")
    if which_snaphu:
        return Path(which_snaphu)
    if project_root is not None:
        local_candidates = (
            project_root / "tools" / "snaphu" / "bin" / "snaphu.exe",
            project_root / "tools" / "snaphu" / "snaphu.exe",
        )
        for cand in local_candidates:
            if cand.is_file():
                return cand
    return None


def _add_node(
    graph: ET.Element,
    node_id: str,
    operator: str,
    sources: list[str] | dict[str, str],
    params: dict[str, object],
) -> ET.Element:
    node = ET.SubElement(graph, "node", {"id": node_id})
    op_el = ET.SubElement(node, "operator")
    op_el.text = operator

    src_el = ET.SubElement(node, "sources")
    if isinstance(sources, list):
        for idx, src_id in enumerate(sources):
            tag = "sourceProduct" if idx == 0 else f"sourceProduct.{idx}"
            ET.SubElement(src_el, tag, {"refid": src_id})
    else:
        for tag, src_id in sources.items():
            ET.SubElement(src_el, tag, {"refid": src_id})

    prm_el = ET.SubElement(node, "parameters", {"class": "com.bc.ceres.binding.dom.XppDomElement"})
    for key, val in params.items():
        if val is None:
            continue
        child = ET.SubElement(prm_el, key)
        if isinstance(val, bool):
            child.text = "true" if val else "false"
        else:
            child.text = str(val)
    return node


def build_ifg_export_graph_xml(
    ref_product: Path,
    sec_product: Path,
    filtered_dim_out: Path,
    snaphu_export_dir: Path,
    params: IfgGraphParams | None = None,
) -> str:
    cfg = params or IfgGraphParams()
    graph = ET.Element("graph", {"id": "Graph"})
    ver = ET.SubElement(graph, "version")
    ver.text = "1.0"

    _add_node(graph, "Read_Ref", "Read", [], {"file": str(ref_product)})
    _add_node(graph, "Read_Sec", "Read", [], {"file": str(sec_product)})

    split_params = {
        "subswath": cfg.subswath,
        "selectedPolarisations": cfg.polarisation,
        "firstBurstIndex": cfg.first_burst,
        "lastBurstIndex": cfg.last_burst,
    }
    _add_node(graph, "Split_Ref", "TOPSAR-Split", ["Read_Ref"], split_params)
    _add_node(graph, "Split_Sec", "TOPSAR-Split", ["Read_Sec"], split_params)

    orbit_params = {
        "orbitType": cfg.orbit_type,
        "polyDegree": 3,
        "continueOnFail": False,
    }
    _add_node(graph, "Orbit_Ref", "Apply-Orbit-File", ["Split_Ref"], orbit_params)
    _add_node(graph, "Orbit_Sec", "Apply-Orbit-File", ["Split_Sec"], orbit_params)

    dem_name = "External DEM" if cfg.external_dem_path is not None else cfg.dem_name
    ext_dem_str = str(cfg.external_dem_path) if cfg.external_dem_path is not None else None

    _add_node(
        graph,
        "BackGeocoding",
        "Back-Geocoding",
        ["Orbit_Ref", "Orbit_Sec"],
        {
            "demName": dem_name,
            "externalDEMFile": ext_dem_str,
            "externalDEMNoDataValue": cfg.external_dem_nodata if ext_dem_str else None,
            "demResamplingMethod": "BILINEAR_INTERPOLATION",
            "resamplingType": "BISINC_5_POINT_INTERPOLATION",
            "maskOutAreaWithoutElevation": True,
            "outputRangeAzimuthOffset": False,
            "outputDerampDemodPhase": False,
            "disableReramp": False,
        },
    )

    ifg_source = "BackGeocoding"
    if not cfg.single_burst:
        _add_node(
            graph,
            "ESD",
            "Enhanced-Spectral-Diversity",
            ["BackGeocoding"],
            {
                "fineWinWidthStr": "512",
                "fineWinHeightStr": "512",
                "fineWinAccAzimuth": "16",
                "fineWinAccRange": "16",
                "fineWinOversampling": "128",
                "xCorrThreshold": "0.1",
                "cohThreshold": "0.3",
                "numBlocksPerOverlap": "10",
                "esdEstimator": "Periodogram",
                "weightFunc": "Inv Quadratic",
                "temporalBaselineType": "Number of images",
                "maxTemporalBaseline": "4",
                "integrationMethod": "L1 and L2",
            },
        )
        ifg_source = "ESD"

    _add_node(
        graph,
        "Interferogram",
        "Interferogram",
        [ifg_source],
        {
            "subtractFlatEarthPhase": True,
            "srpPolynomialDegree": 5,
            "srpNumberPoints": 501,
            "orbitDegree": 3,
            "includeCoherence": True,
            "cohWinAz": 2,
            "cohWinRg": 10,
            "squarePixel": True,
            "subtractTopographicPhase": False,
        },
    )

    _add_node(
        graph,
        "Deburst",
        "TOPSAR-Deburst",
        ["Interferogram"],
        {"selectedPolarisations": cfg.polarisation},
    )

    _add_node(
        graph,
        "TopoPhaseRemoval",
        "TopographicPhaseRemoval",
        ["Deburst"],
        {
            "orbitDegree": 3,
            "demName": dem_name,
            "externalDEMFile": ext_dem_str,
            "externalDEMNoDataValue": cfg.external_dem_nodata if ext_dem_str else None,
            "tileExtensionPercent": 100,
            "outputTopoPhaseBand": False,
            "outputElevationBand": True,
            "outputLatLonBands": False,
        },
    )

    _add_node(
        graph,
        "Multilook",
        "Multilook",
        ["TopoPhaseRemoval"],
        {
            "nRgLooks": cfg.n_rg_looks,
            "nAzLooks": cfg.n_az_looks,
            "outputIntensity": False,
            "grSquarePixel": True,
        },
    )

    _add_node(
        graph,
        "Goldstein",
        "GoldsteinPhaseFiltering",
        ["Multilook"],
        {
            "alpha": 1.0,
            "FFTSizeString": "64",
            "windowSizeString": "3",
            "useCoherenceMask": False,
            "coherenceThreshold": 0.2,
        },
    )

    _add_node(
        graph,
        "Write_Filtered",
        "Write",
        ["Goldstein"],
        {"file": str(filtered_dim_out), "formatName": "BEAM-DIMAP"},
    )

    _add_node(
        graph,
        "SnaphuExport",
        "SnaphuExport",
        ["Goldstein"],
        {
            "targetFolder": str(snaphu_export_dir),
            "statCostMode": cfg.snaphu_cost_mode,
            "initMethod": cfg.snaphu_init_method,
            "numberOfTileRows": 1,
            "numberOfTileCols": 1,
            "numberOfProcessors": cfg.snaphu_nproc,
            "rowOverlap": cfg.snaphu_row_overlap,
            "colOverlap": cfg.snaphu_col_overlap,
            "tileCostThreshold": cfg.snaphu_tile_cost_threshold,
        },
    )

    ET.indent(graph, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(graph, encoding="unicode")


def parse_snaphu_conf(conf_path: Path) -> list[str]:
    text = conf_path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        m = re.match(r"^\s*#\s*(snaphu\s+.+)$", line)
        if m:
            args = shlex.split(m.group(1), posix=True)
            if args and args[0] == "snaphu":
                return args[1:]
    raise ValueError(f"Could not locate snaphu command comment in {conf_path}")


def build_import_geocode_graph_xml(
    filtered_dim: Path,
    unwrapped_hdr: Path,
    output_tif: Path,
    external_dem_path: Path | None = None,
    external_dem_nodata: float = -32768.0,
    dem_name: str = "Copernicus 30m Global DEM",
    pixel_spacing_m: float = 30.0,
) -> str:
    graph = ET.Element("graph", {"id": "Graph"})
    ver = ET.SubElement(graph, "version")
    ver.text = "1.0"

    _add_node(graph, "Read_Wrapped", "Read", [], {"file": str(filtered_dim)})
    _add_node(graph, "Read_Unwrapped", "Read", [], {"file": str(unwrapped_hdr)})

    _add_node(
        graph,
        "SnaphuImport",
        "SnaphuImport",
        ["Read_Wrapped", "Read_Unwrapped"],
        {"doNotKeepWrapped": False},
    )

    resolved_dem = "External DEM" if external_dem_path is not None else dem_name
    ext_dem_str = str(external_dem_path) if external_dem_path is not None else None

    _add_node(
        graph,
        "TerrainCorrection",
        "Terrain-Correction",
        ["SnaphuImport"],
        {
            "demName": resolved_dem,
            "externalDEMFile": ext_dem_str,
            "externalDEMNoDataValue": external_dem_nodata if ext_dem_str else None,
            "demResamplingMethod": "BILINEAR_INTERPOLATION",
            "imgResamplingMethod": "BILINEAR_INTERPOLATION",
            "pixelSpacingInMeter": pixel_spacing_m,
            "mapProjection": WGS84_WKT,
            "nodataValueAtSea": False,
            "saveDEM": True,
            "saveLatLon": False,
            "saveIncidenceAngleFromEllipsoid": True,
            "saveLocalIncidenceAngle": True,
            "saveProjectedLocalIncidenceAngle": False,
            "saveSelectedSourceBand": True,
            "saveLayoverShadowMask": True,
        },
    )

    _add_node(
        graph,
        "Write_GeoTIFF",
        "Write",
        ["TerrainCorrection"],
        {"file": str(output_tif), "formatName": "GeoTIFF-BigTIFF"},
    )

    ET.indent(graph, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(graph, encoding="unicode")