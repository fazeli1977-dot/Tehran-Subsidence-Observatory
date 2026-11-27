from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import rasterio

CATEGORY_LABELS: dict[str, dict[str, str]] = {
    "motorway": {"en": "Motorways / Freeways", "fa": "آزادراه‌ها"},
    "trunk": {"en": "Major Highways", "fa": "بزرگراه‌ها و شریان‌های اصلی"},
    "rail": {"en": "National Railway", "fa": "خطوط راه‌آهن"},
    "subway": {"en": "Tehran Metro / Urban Rail", "fa": "خطوط مترو و قطار شهری"},
    "hospital": {"en": "Hospitals", "fa": "بیمارستان‌ها"},
    "substation": {"en": "Power Substations", "fa": "پست‌های برق"},
    "aeroway": {"en": "Airports & Runways", "fa": "فرودگاه‌ها و باندهای پرواز"},
}


def _classify_element(tags: dict[str, Any]) -> str | None:
    if tags.get("highway") in ("motorway", "trunk"):
        return str(tags["highway"])
    if tags.get("railway") in ("rail", "subway"):
        return str(tags["railway"])
    if tags.get("amenity") == "hospital":
        return "hospital"
    if tags.get("power") == "substation":
        return "substation"
    if tags.get("aeroway") in ("aerodrome", "runway"):
        return "aeroway"
    return None


def _downsample_coords(pts: list[list[float]], max_pts: int = 24) -> list[list[float]]:
    if len(pts) <= max_pts:
        return pts
    step = max(1, (len(pts) - 1) // (max_pts - 1))
    sampled = pts[::step]
    if sampled[-1] != pts[-1]:
        sampled.append(pts[-1])
    return sampled


def build_clean_osm_geojson(raw_json_path: Path, out_geojson_path: Path, force: bool = False) -> dict[str, Any]:
    """Normalize Overpass raw response into lightweight WGS84 GeoJSON with deduplicated features."""
    if out_geojson_path.exists() and not force:
        return json.loads(out_geojson_path.read_text(encoding="utf-8"))

    raw = json.loads(raw_json_path.read_text(encoding="utf-8"))
    features: list[dict[str, Any]] = []
    seen_ids: set[tuple[str, int]] = set()

    for el in raw.get("elements", []):
        key = (str(el.get("type", "")), int(el.get("id", 0)))
        if key in seen_ids:
            continue
        seen_ids.add(key)
        tags = el.get("tags", {})
        cat = _classify_element(tags)
        if not cat:
            continue

        geom: dict[str, Any] | None = None
        rep_pt: tuple[float, float] | None = None
        if el["type"] == "node" and "lat" in el and "lon" in el:
            lon, lat = round(float(el["lon"]), 5), round(float(el["lat"]), 5)
            geom = {"type": "Point", "coordinates": [lon, lat]}
            rep_pt = (lon, lat)
        elif "geometry" in el and len(el["geometry"]) >= 2:
            coords = [[round(float(g["lon"]), 5), round(float(g["lat"]), 5)] for g in el["geometry"]]
            is_point_like = cat in ("hospital", "substation", "aeroway") and tags.get("aeroway") != "runway"
            if is_point_like:
                xs = [c[0] for c in coords]
                ys = [c[1] for c in coords]
                lon, lat = round(sum(xs) / len(xs), 5), round(sum(ys) / len(ys), 5)
                geom = {"type": "Point", "coordinates": [lon, lat]}
                rep_pt = (lon, lat)
            else:
                coords = _downsample_coords(coords)
                geom = {"type": "LineString", "coordinates": coords}
                mid = coords[len(coords) // 2]
                rep_pt = (mid[0], mid[1])

        if geom is None or rep_pt is None:
            continue

        name_fa = tags.get("name:fa") or tags.get("name") or CATEGORY_LABELS[cat]["fa"]
        name_en = tags.get("name:en") or tags.get("int_name") or tags.get("ref") or name_fa or CATEGORY_LABELS[cat]["en"]
        features.append(
            {
                "type": "Feature",
                "geometry": geom,
                "properties": {
                    "osm_id": f"{el['type']}/{el['id']}",
                    "category": cat,
                    "name_fa": str(name_fa),
                    "name_en": str(name_en),
                    "ref": str(tags.get("ref", "")),
                    "rep_lon": rep_pt[0],
                    "rep_lat": rep_pt[1],
                },
            }
        )

    fc = {"type": "FeatureCollection", "features": features}
    out_geojson_path.parent.mkdir(parents=True, exist_ok=True)
    out_geojson_path.write_text(json.dumps(fc, ensure_ascii=False), encoding="utf-8", newline="\n")
    return fc


def compute_osm_exposure(geojson_path: Path, raster_dir: Path, category_filter: str | None = None) -> dict[str, Any]:
    """Screen OSM features against Vertical (or fallback Desc LOS) deformation grids."""
    fc = json.loads(geojson_path.read_text(encoding="utf-8"))
    vert_cog = raster_dir / "vertical_velocity_mm_yr.cog.tif"
    desc_cog = raster_dir / "desc_los_velocity_mm_yr.cog.tif"

    with rasterio.open(vert_cog) as vsrc, rasterio.open(desc_cog) as dsrc:
        v_arr = vsrc.read(1).astype(np.float64)
        d_arr = dsrc.read(1).astype(np.float64)
        tr = vsrc.transform
        rows, cols = v_arr.shape

        def _sample_coord(lon: float, lat: float) -> tuple[float | None, str]:
            r = int((lat - tr.f) / tr.e)
            c = int((lon - tr.c) / tr.a)
            if not (0 <= r < rows and 0 <= c < cols):
                return None, "outside"
            vv = float(v_arr[r, c])
            if np.isfinite(vv):
                return vv, "2d_vertical"
            dv = float(d_arr[r, c])
            if np.isfinite(dv):
                return dv, "desc_los_only"
            return None, "uncovered"

        counts_by_cat: dict[str, Counter[str]] = {k: Counter() for k in CATEGORY_LABELS}
        hotspots: list[dict[str, Any]] = []
        filtered_features: list[dict[str, Any]] = []

        for feat in fc["features"]:
            p = feat["properties"]
            cat = p["category"]
            c = counts_by_cat[cat]
            c["total"] += 1

            g = feat["geometry"]
            pts = [g["coordinates"]] if g["type"] == "Point" else g["coordinates"]
            vals: list[float] = []
            sources: list[str] = []
            for lon, lat in pts:
                val, src_tag = _sample_coord(float(lon), float(lat))
                if val is not None:
                    vals.append(val)
                    sources.append(src_tag)

            if not vals:
                c["uncovered"] += 1
                p["sampled_mm_yr"] = None
                p["rate_source"] = "uncovered"
            else:
                min_val = min(vals)
                src_label = "2d_vertical" if "2d_vertical" in sources else "desc_los_only"
                p["sampled_mm_yr"] = round(min_val, 1)
                p["rate_source"] = src_label
                c["covered"] += 1
                if min_val <= -30.0:
                    c["gt_30_mm_yr"] += 1
                if min_val <= -50.0:
                    c["gt_50_mm_yr"] += 1
                if min_val <= -100.0:
                    c["gt_100_mm_yr"] += 1
                if min_val <= -200.0:
                    c["gt_200_mm_yr"] += 1

                if min_val <= -80.0 and cat in ("hospital", "substation", "rail", "subway", "motorway", "aeroway"):
                    hotspots.append(
                        {
                            "osm_id": p["osm_id"],
                            "category": cat,
                            "name_en": p["name_en"],
                            "name_fa": p["name_fa"],
                            "rate_mm_yr": round(min_val, 1),
                            "rate_source": src_label,
                            "lon": p["rep_lon"],
                            "lat": p["rep_lat"],
                        }
                    )

            if category_filter in (None, "", "all") or cat == category_filter:
                filtered_features.append(feat)

    hotspots.sort(key=lambda x: x["rate_mm_yr"])
    dedup_hotspots = []
    seen_names = set()
    for h in hotspots:
        nf = " ".join(h["name_fa"].replace("\u200c", "").replace("\u064a", "\u06cc").replace("\u0643", "\u06a9").lower().split())
        ne = " ".join(h["name_en"].replace("\u200c", "").lower().split())
        kf = (h["category"], "fa", nf) if nf else None
        ke = (h["category"], "en", ne) if ne else None
        if (kf and kf in seen_names) or (ke and ke in seen_names):
            continue
        if kf: seen_names.add(kf)
        if ke: seen_names.add(ke)
        dedup_hotspots.append(h)
    hotspots = dedup_hotspots
    summary_rows = []
    for cat, labels in CATEGORY_LABELS.items():
        c = counts_by_cat[cat]
        summary_rows.append(
            {
                "category": cat,
                "label_en": labels["en"],
                "label_fa": labels["fa"],
                "total": int(c["total"]),
                "covered": int(c["covered"]),
                "uncovered": int(c["uncovered"]),
                "gt_30_mm_yr": int(c["gt_30_mm_yr"]),
                "gt_50_mm_yr": int(c["gt_50_mm_yr"]),
                "gt_100_mm_yr": int(c["gt_100_mm_yr"]),
                "gt_200_mm_yr": int(c["gt_200_mm_yr"]),
            }
        )

    return {
        "source": "OpenStreetMap Overpass API (Tehran Basin Snapshot)",
        "disclaimer_en": "Screening-level ~100 m InSAR intersection only; NOT an engineering structural assessment.",
        "disclaimer_fa": "پایش غربالگری در مقیاس ~۱۰۰ متر است و به هیچ‌وجه جایگزین ارزیابی سازه‌ای و مهندسی نیست.",
        "summary": summary_rows,
        "top_exposed_features": hotspots[:40],
        "geojson": {"type": "FeatureCollection", "features": filtered_features},
    }
