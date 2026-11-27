from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import rasterio
from PIL import Image
from rasterio.io import MemoryFile
from shapely.geometry import Point, shape


@dataclass(frozen=True)
class LayerSpec:
    key: str
    filename: str
    title_en: str
    title_fa: str
    unit: str
    convention_en: str
    convention_fa: str
    palette: str
    vmin: float
    vmax: float


LAYER_SPECS: dict[str, LayerSpec] = {
    "vertical": LayerSpec(
        key="vertical",
        filename="vertical_velocity_mm_yr.cog.tif",
        title_en="Vertical Velocity (2D Asc+Desc)",
        title_fa="سرعت نشست/بالاآمدگی قائم (ترکیب صعودی+نزولی)",
        unit="mm/yr",
        convention_en="Negative = land subsidence (downward), Positive = uplift",
        convention_fa="مقدار منفی = فرونشست زمین، مقدار مثبت = بالاآمدگی",
        palette="subsidence",
        vmin=-300.0,
        vmax=30.0,
    ),
    "desc_los": LayerSpec(
        key="desc_los",
        filename="desc_los_velocity_mm_yr.cog.tif",
        title_en="Descending LOS Velocity (Tracks D35 / D137)",
        title_fa="سرعت در راستای دید ماهواره - گذر نزولی (D35/D137)",
        unit="mm/yr",
        convention_en="Negative = motion away from satellite (mainly subsidence)",
        convention_fa="مقدار منفی = دورشدن از ماهواره (عمدتاً فرونشست)",
        palette="subsidence",
        vmin=-250.0,
        vmax=30.0,
    ),
    "asc_los": LayerSpec(
        key="asc_los",
        filename="asc_los_velocity_mm_yr.cog.tif",
        title_en="Ascending LOS Velocity (Track A28)",
        title_fa="سرعت در راستای دید ماهواره - گذر صعودی (A28)",
        unit="mm/yr",
        convention_en="Negative = motion away from satellite (mainly subsidence)",
        convention_fa="مقدار منفی = دورشدن از ماهواره (عمدتاً فرونشست)",
        palette="subsidence",
        vmin=-250.0,
        vmax=30.0,
    ),
    "east_west": LayerSpec(
        key="east_west",
        filename="east_west_velocity_mm_yr.cog.tif",
        title_en="East-West Horizontal Velocity",
        title_fa="مولفه افقی جابه‌جایی شرق-غرب",
        unit="mm/yr",
        convention_en="Positive = Eastward motion, Negative = Westward motion",
        convention_fa="مثبت = حرکت به شرق، منفی = حرکت به غرب",
        palette="diverging_sym",
        vmin=-60.0,
        vmax=60.0,
    ),
    "vertical_std": LayerSpec(
        key="vertical_std",
        filename="vertical_std_mm_yr.cog.tif",
        title_en="Vertical Velocity 1-Sigma Uncertainty",
        title_fa="عدم‌قطعیت یک‌سیگمای سرعت قائم",
        unit="mm/yr (1-sigma)",
        convention_en="Lower values indicate tighter phase inversion precision",
        convention_fa="مقادیر کمتر نشان‌دهنده دقت بالاتر برآورد است",
        palette="uncertainty",
        vmin=0.0,
        vmax=25.0,
    ),
    "desc_tcoh": LayerSpec(
        key="desc_tcoh",
        filename="desc_temporal_coherence.cog.tif",
        title_en="Descending Temporal Coherence",
        title_fa="همدوسی زمانی گذر نزولی",
        unit="0-1",
        convention_en=">= 0.72 retained; higher = cleaner InSAR scatterer stability",
        convention_fa="بزرگ‌تر یا مساوی ۰٫۷۲ معتبر است؛ بالاتر = پایداری بهتر پیکسل",
        palette="coherence",
        vmin=0.70,
        vmax=1.0,
    ),
}


def _lerp_palette(norm: np.ndarray, stops: list[tuple[float, tuple[int, int, int, int]]]) -> np.ndarray:
    x = np.clip(norm, 0.0, 1.0)
    positions = np.array([s[0] for s in stops], dtype=np.float64)
    colors = np.array([s[1] for s in stops], dtype=np.float64)
    out = np.zeros((*norm.shape, 4), dtype=np.uint8)
    for ch in range(4):
        out[..., ch] = np.clip(np.interp(x, positions, colors[:, ch]), 0, 255).astype(np.uint8)
    return out


PALETTE_STOPS: dict[str, list[tuple[float, tuple[int, int, int, int]]]] = {
    # Normalized across [-300, +30] -> -300=0.0, -150=0.454, -75=0.682, -25=0.833, 0=0.909, +30=1.0
    "subsidence": [
        (0.00, (94, 0, 44, 240)),
        (0.45, (186, 24, 43, 235)),
        (0.68, (244, 93, 51, 225)),
        (0.83, (253, 184, 99, 200)),
        (0.90, (215, 224, 234, 105)),
        (0.92, (215, 224, 234, 105)),
        (1.00, (33, 150, 196, 190)),
    ],
    "diverging_sym": [
        (0.00, (178, 24, 43, 225)),
        (0.30, (244, 140, 96, 190)),
        (0.50, (235, 239, 244, 110)),
        (0.70, (103, 169, 207, 190)),
        (1.00, (33, 102, 172, 225)),
    ],
    "uncertainty": [
        (0.00, (26, 152, 130, 150)),
        (0.40, (254, 217, 118, 195)),
        (0.75, (253, 141, 60, 220)),
        (1.00, (189, 0, 38, 235)),
    ],
    "coherence": [
        (0.00, (247, 182, 82, 170)),
        (0.45, (65, 182, 196, 195)),
        (1.00, (12, 92, 117, 220)),
    ],
}


class ObservatoryStore:
    """In-memory spatial cache for Tehran Subsidence Observatory API."""

    def __init__(self, project_root: Path) -> None:
        self.root = project_root
        self.proc_dir = project_root / "data" / "processed" / "province" / "province_2026"
        self.pilot_dir = project_root / "data" / "processed" / "sbas" / "pilot_s1d_2026"
        self.boundaries_dir = project_root / "data" / "cache" / "boundaries" / "boundaries"
        self.climate_cache = project_root / "data" / "cache" / "climate" / "openmeteo_tehran_2025_2026.json"
        self.osm_raw = project_root / "data" / "cache" / "osm" / "overpass_tehran_raw.json"
        self.osm_geojson = project_root / "data" / "cache" / "osm" / "tehran_infrastructure.geojson"
        self.h5_path = self.proc_dir / "province_timeseries.h5"

        self._rasters: dict[str, dict[str, Any]] = {}
        self._png_cache: dict[str, bytes] = {}
        self._json_cache: dict[Path, Any] = {}
        self._counties_fc_cache: dict[str, Any] | None = None
        self._meta_cache: dict[str, Any] | None = None
        self._climate_cache: dict[str, Any] | None = None
        self._osm_cache: dict[str, dict[str, Any]] = {}
        self._county_shapes: list[tuple[dict[str, Any], Any]] | None = None
        self._load_counties()

    def _read_json_cached(self, path: Path) -> Any:
        if path not in self._json_cache:
            self._json_cache[path] = json.loads(path.read_text(encoding="utf-8"))
        return self._json_cache[path]

    def get_province_summary(self) -> dict[str, Any]:
        return self._read_json_cached(self.proc_dir / "province_summary.json")

    def get_county_stats(self) -> list[dict[str, Any]]:
        return self._read_json_cached(self.proc_dir / "county_stats.json")

    def get_pilot_summary(self) -> dict[str, Any] | None:
        p = self.pilot_dir / "sbas_summary.json"
        return self._read_json_cached(p) if p.exists() else None

    def get_province_boundary(self) -> dict[str, Any]:
        return self._read_json_cached(self.boundaries_dir / "tehran_province_ir028.geojson")

    def get_enriched_counties_fc(self) -> dict[str, Any]:
        if self._counties_fc_cache is not None:
            return self._counties_fc_cache
        fc = json.loads((self.boundaries_dir / "tehran_counties_ir028.geojson").read_text(encoding="utf-8"))
        by_pcode = {s["adm2_pcode"]: s for s in self.get_county_stats()}
        for feat in fc.get("features", []):
            props = feat.setdefault("properties", {})
            st = by_pcode.get(props.get("adm2_pcode", ""))
            if not st:
                continue
            m = st["metrics"]
            v_cov = m.get("vertical_mm_yr", {}).get("valid_coverage_pct", 0.0)
            d_cov = m.get("desc_los_mm_yr", {}).get("valid_coverage_pct", 0.0)
            v_min = m.get("vertical_mm_yr", {}).get("min")
            d_min = m.get("desc_los_mm_yr", {}).get("min")
            peak = v_min if v_min is not None else d_min
            if peak is None or (d_cov < 1.0 and v_cov < 1.0):
                severity = "uncovered_or_marginal"
            elif peak <= -200.0:
                severity = "extreme"
            elif peak <= -100.0:
                severity = "severe"
            elif peak <= -30.0:
                severity = "moderate"
            else:
                severity = "low_or_stable"
            props["stats"] = st
            props["severity"] = severity
            props["coverage_mode"] = "2d_vertical" if v_cov >= 5.0 else ("desc_los_only" if d_cov >= 1.0 else "marginal")
        self._counties_fc_cache = fc
        return fc

    def get_processing_metadata(self) -> dict[str, Any]:
        if self._meta_cache is not None:
            return self._meta_cache
        summary = self.get_province_summary()
        ms = summary.get("mosaic_summary", {})
        desc_cnt = len(ms.get("DESCENDING", {}).get("offsets_mm_yr", []))
        asc_cnt = len(ms.get("ASCENDING", {}).get("offsets_mm_yr", []))
        all_dates: list[str] = []
        if self.h5_path.exists():
            d_c, a_c = 0, 0
            with h5py.File(self.h5_path, "r") as hf:
                for grp in hf.get("bursts", {}).values():
                    if str(grp.attrs.get("direction", "")) == "DESCENDING":
                        d_c += 1
                    elif str(grp.attrs.get("direction", "")) == "ASCENDING":
                        a_c += 1
                    for d in grp["dates_iso"][:]:
                        all_dates.append((d.decode("utf-8") if isinstance(d, bytes) else str(d))[:10])
            if d_c:
                desc_cnt = d_c
            if a_c:
                asc_cnt = a_c
        start_d = min(all_dates) if all_dates else str(summary.get("start_iso", ""))[:10]
        end_d = max(all_dates) if all_dates else str(summary.get("end_iso", ""))[:10]
        self._meta_cache = {
            "start_date": start_d,
            "end_date": end_d,
            "desc_bursts_active": desc_cnt,
            "asc_bursts_active": asc_cnt,
        }
        return self._meta_cache

    def get_climate(self) -> dict[str, Any]:
        if self._climate_cache is None:
            from tso.adapters.climate import load_or_fetch_tehran_climate
            self._climate_cache = load_or_fetch_tehran_climate(self.climate_cache)
        return self._climate_cache

    def get_osm_exposure(self, category: str = "all") -> dict[str, Any] | None:
        key = category or "all"
        if key not in self._osm_cache:
            from tso.adapters.osm import build_clean_osm_geojson, compute_osm_exposure
            if not self.osm_geojson.exists() and self.osm_raw.exists():
                build_clean_osm_geojson(self.osm_raw, self.osm_geojson)
            if not self.osm_geojson.exists():
                return None
            self._osm_cache[key] = compute_osm_exposure(self.osm_geojson, self.proc_dir, category_filter=key)
        return self._osm_cache[key]

    def _load_counties(self) -> None:
        counties_path = self.boundaries_dir / "tehran_counties_ir028.geojson"
        if not counties_path.exists():
            self._county_shapes = []
            return
        fc = json.loads(counties_path.read_text(encoding="utf-8"))
        self._county_shapes = [(feat.get("properties", {}), shape(feat["geometry"])) for feat in fc.get("features", [])]

    def _get_raster(self, filename: str) -> dict[str, Any]:
        if filename not in self._rasters:
            path = self.proc_dir / filename
            if not path.exists():
                raise FileNotFoundError(f"Missing raster product: {path}")
            with rasterio.open(path) as src:
                arr = src.read(1).astype(np.float32)
                self._rasters[filename] = {
                    "array": arr,
                    "transform": src.transform,
                    "bounds": [float(src.bounds.left), float(src.bounds.bottom), float(src.bounds.right), float(src.bounds.top)],
                    "shape": arr.shape,
                    "crs": str(src.crs),
                }
        return self._rasters[filename]

    def list_layers(self) -> list[dict[str, Any]]:
        layers = []
        for spec in LAYER_SPECS.values():
            path = self.proc_dir / spec.filename
            if not path.exists():
                continue
            r = self._get_raster(spec.filename)
            stops = PALETTE_STOPS[spec.palette]
            legend = [
                {
                    "value": round(spec.vmin + p * (spec.vmax - spec.vmin), 1),
                    "rgba": list(rgba),
                }
                for p, rgba in stops
            ]
            layers.append(
                {
                    "key": spec.key,
                    "title_en": spec.title_en,
                    "title_fa": spec.title_fa,
                    "unit": spec.unit,
                    "convention_en": spec.convention_en,
                    "convention_fa": spec.convention_fa,
                    "bounds": r["bounds"],
                    "shape": list(r["shape"]),
                    "vmin": spec.vmin,
                    "vmax": spec.vmax,
                    "legend": legend,
                }
            )
        return layers

    def render_overlay_png(self, layer_key: str) -> bytes:
        if layer_key not in LAYER_SPECS:
            raise KeyError(f"Unknown raster layer: {layer_key}")
        if layer_key in self._png_cache:
            return self._png_cache[layer_key]

        spec = LAYER_SPECS[layer_key]
        r = self._get_raster(spec.filename)
        arr = r["array"].astype(np.float64)
        valid = np.isfinite(arr)
        norm = (arr - spec.vmin) / max(spec.vmax - spec.vmin, 1e-6)
        rgba = _lerp_palette(np.where(valid, norm, 0.5), PALETTE_STOPS[spec.palette])
        rgba[~valid, 3] = 0

        img = Image.fromarray(rgba, mode="RGBA")
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        out = buf.getvalue()
        self._png_cache[layer_key] = out
        return out

    def export_raster_with_metadata(self, layer_key: str) -> tuple[bytes, str]:
        if layer_key not in LAYER_SPECS:
            raise KeyError(f"Unknown raster layer: {layer_key}")
        spec = LAYER_SPECS[layer_key]
        r = self._get_raster(spec.filename)
        arr = r["array"]
        profile = {
            "driver": "GTiff",
            "height": arr.shape[0],
            "width": arr.shape[1],
            "count": 1,
            "dtype": "float32",
            "crs": "EPSG:4326",
            "transform": r["transform"],
            "nodata": np.nan,
            "compress": "deflate",
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256,
        }
        with MemoryFile() as memfile:
            with memfile.open(**profile) as dst:
                dst.write(arr, 1)
                dst.update_tags(
                    AREA_OR_POINT="Area",
                    TSO_LAYER=spec.key,
                    TSO_TITLE_EN=spec.title_en,
                    TSO_UNITS=spec.unit,
                    TSO_CONVENTION=spec.convention_en,
                    TSO_PERIOD=f"{self.get_processing_metadata()['start_date']} to {self.get_processing_metadata()['end_date']} (Sentinel-1A/1D IW TOPS)",
                    TSO_SOURCE="ESA Copernicus Sentinel-1 Multi-Burst SBAS (Tehran Subsidence Observatory)",
                )
            data = memfile.read()
        return data, f"tso_tehran_2026_{spec.key}.tif"

    def _find_county(self, lon: float, lat: float) -> dict[str, str] | None:
        pt = Point(lon, lat)
        for props, geom in self._county_shapes or []:
            if geom.contains(pt):
                return {
                    "adm2_pcode": str(props.get("adm2_pcode", "")),
                    "name_en": str(props.get("adm2_name", "")),
                    "name_fa": str(props.get("adm2_name1", "")),
                }
        return None

    def _sample_file(self, filename: str, lon: float, lat: float) -> float | None:
        r = self._get_raster(filename)
        tr = r["transform"]
        rows, cols = r["shape"]
        row = int((lat - tr.f) / tr.e)
        col = int((lon - tr.c) / tr.a)
        if not (0 <= row < rows and 0 <= col < cols):
            return None
        val = float(r["array"][row, col])
        return round(val, 2) if np.isfinite(val) else None

    def query_point(self, lat: float, lon: float) -> dict[str, Any]:
        ref = self._get_raster("desc_los_velocity_mm_yr.cog.tif")
        tr = ref["transform"]
        rows, cols = ref["shape"]
        row = int((lat - tr.f) / tr.e)
        col = int((lon - tr.c) / tr.a)
        inside_grid = 0 <= row < rows and 0 <= col < cols
        county = self._find_county(lon, lat)

        metrics = {
            "vertical_mm_yr": self._sample_file("vertical_velocity_mm_yr.cog.tif", lon, lat) if inside_grid else None,
            "vertical_std_mm_yr": self._sample_file("vertical_std_mm_yr.cog.tif", lon, lat) if inside_grid else None,
            "east_west_mm_yr": self._sample_file("east_west_velocity_mm_yr.cog.tif", lon, lat) if inside_grid else None,
            "east_west_std_mm_yr": self._sample_file("east_west_std_mm_yr.cog.tif", lon, lat) if inside_grid else None,
            "desc_los_mm_yr": self._sample_file("desc_los_velocity_mm_yr.cog.tif", lon, lat) if inside_grid else None,
            "desc_los_std_mm_yr": self._sample_file("desc_los_std_mm_yr.cog.tif", lon, lat) if inside_grid else None,
            "desc_temporal_coherence": self._sample_file("desc_temporal_coherence.cog.tif", lon, lat) if inside_grid else None,
            "asc_los_mm_yr": self._sample_file("asc_los_velocity_mm_yr.cog.tif", lon, lat) if inside_grid else None,
            "asc_los_std_mm_yr": self._sample_file("asc_los_std_mm_yr.cog.tif", lon, lat) if inside_grid else None,
            "asc_temporal_coherence": self._sample_file("asc_temporal_coherence.cog.tif", lon, lat) if inside_grid else None,
        }

        if metrics["vertical_mm_yr"] is not None:
            cov_status = "dual_geometry"
        elif metrics["desc_los_mm_yr"] is not None or metrics["asc_los_mm_yr"] is not None:
            cov_status = "single_geometry_only"
        else:
            cov_status = "no_sar_coverage"

        desc_pts: dict[str, list[tuple[float, float, str]]] = {}
        asc_pts: dict[str, list[tuple[float, float, str]]] = {}
        if inside_grid and self.h5_path.exists():
            with h5py.File(self.h5_path, "r") as hf:
                for b_id, grp in hf["bursts"].items():
                    r0, r1 = int(grp.attrs["r0"]), int(grp.attrs["r1"])
                    c0, c1 = int(grp.attrs["c0"]), int(grp.attrs["c1"])
                    if not (r0 <= row < r1 and c0 <= col < c1):
                        continue
                    lr, lc = row - r0, col - c0
                    tc = float(grp["temporal_coherence"][lr, lc])
                    if not np.isfinite(tc) or tc < 0.72:
                        continue
                    curve = grp["timeseries_mm"][:, lr, lc]
                    if not np.all(np.isfinite(curve)):
                        continue
                    dates = [d.decode("utf-8")[:10] if isinstance(d, bytes) else str(d)[:10] for d in grp["dates_iso"][:]]
                    target = desc_pts if str(grp.attrs["direction"]) == "DESCENDING" else asc_pts
                    for dt_str, val in zip(dates, curve):
                        target.setdefault(dt_str, []).append((float(val), max(tc, 0.1), str(b_id)))

        def _collapse_series(bucket: dict[str, list[tuple[float, float, str]]]) -> list[dict[str, Any]]:
            out = []
            for dt_str in sorted(bucket):
                entries = bucket[dt_str]
                wsum = sum(e[1] for e in entries)
                avg_v = sum(e[0] * e[1] for e in entries) / max(wsum, 1e-6)
                out.append(
                    {
                        "date": dt_str,
                        "displacement_mm": round(avg_v, 2),
                        "burst_ids": sorted({e[2] for e in entries}),
                    }
                )
            return out

        return {
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "grid_rc": [row, col] if inside_grid else None,
            "inside_province": county is not None,
            "county": county,
            "coverage_status": cov_status,
            "metrics": metrics,
            "descending_series": _collapse_series(desc_pts),
            "ascending_series": _collapse_series(asc_pts),
        }
