from __future__ import annotations

import csv
import io
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, Response

from tso.api.raster_service import ObservatoryStore

router = APIRouter(prefix="/api")


def _store(request: Request) -> ObservatoryStore:
    return request.app.state.store


@router.get("/health")
def health(request: Request) -> dict[str, Any]:
    store = _store(request)
    summary_path = store.proc_dir / "province_summary.json"
    return {
        "status": "ok",
        "product_ready": summary_path.exists(),
        "timeseries_h5_ready": store.h5_path.exists(),
    }


@router.get("/overview")
def overview(request: Request) -> dict[str, Any]:
    store = _store(request)
    summary = store.get_province_summary()
    county_stats = store.get_county_stats()
    pilot = store.get_pilot_summary()
    meta = store.get_processing_metadata()

    covered_counties = sum(1 for c in county_stats if c["metrics"].get("desc_los_mm_yr", {}).get("valid_pixels", 0) > 0)
    dual_counties = sum(1 for c in county_stats if c["metrics"].get("vertical_mm_yr", {}).get("valid_pixels", 0) > 0)

    return {
        "title_en": "Tehran Subsidence Observatory",
        "title_fa": "رصدخانه فرونشست زمین استان تهران",
        "boundary_source": "OCHA HDX Iran COD-AB (IR028 - 16 Counties, 13,613.39 km2)",
        "active_window": {
            "start_date": meta["start_date"],
            "end_date": meta["end_date"],
            "label_en": "2026 Monitoring Epoch (Sentinel-1A -> Sentinel-1D IW TOPS Handoff)",
            "label_fa": "پایش سال ۲۰۲۶ (ادغام پیوسته سنتینل-1A و سنتینل-1D در حالت TOPS)",
        },
        "coverage": {
            "total_counties": len(county_stats),
            "counties_with_desc": covered_counties,
            "counties_with_2d_vertical": dual_counties,
            "desc_bursts_active": meta["desc_bursts_active"],
            "asc_bursts_active": meta["asc_bursts_active"],
            "desc_province_pct": summary["mosaic_summary"]["DESCENDING"]["valid_province_pct"],
            "asc_province_pct": summary["mosaic_summary"]["ASCENDING"]["valid_province_pct"],
        },
        "province_summary": summary,
        "pilot_highres_summary": pilot,
        "scientific_notes": [
            {
                "en": "Negative velocity indicates subsidence (downward / away from SAR sensor); stable urban bedrock anchors near 0 mm/yr.",
                "fa": "سرعت منفی به معنای فرونشست (نشست به سمت پایین / دورشدن از حسگر) است؛ سنگ‌بستر پایدار شهری نزدیک صفر تراز شده است.",
            },
            {
                "en": "Areas outside acquired burst footprints or high Alborz slopes (tcoh < 0.72) are explicitly reported as uncovered with zero extrapolation.",
                "fa": "نقاط خارج از محدوده برست‌های پردازش‌شده یا دامنه‌های پرشیب البرز (همدوسی < 0.72) صراحتاً بدون پوشش گزارش می‌شوند و هیچ برون‌یابی مصنوعی انجام نشده است.",
            },
        ],
    }


@router.get("/boundaries/province")
def boundary_province(request: Request) -> dict[str, Any]:
    return _store(request).get_province_boundary()


@router.get("/boundaries/counties")
def boundary_counties(request: Request) -> dict[str, Any]:
    return _store(request).get_enriched_counties_fc()


@router.get("/raster/layers")
def raster_layers(request: Request) -> dict[str, Any]:
    return {"layers": _store(request).list_layers()}


@router.get("/raster/{layer}/overlay.png")
def raster_overlay_png(layer: str, request: Request) -> Response:
    try:
        png = _store(request).render_overlay_png(layer)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(content=png, media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})


@router.get("/query/point")
def query_point(
    request: Request,
    lat: float = Query(..., ge=34.5, le=36.5),
    lon: float = Query(..., ge=50.0, le=53.6),
) -> dict[str, Any]:
    return _store(request).query_point(lat=lat, lon=lon)


@router.get("/climate/tehran")
def climate_tehran(request: Request) -> dict[str, Any]:
    return _store(request).get_climate()


@router.get("/exposure/osm")
def exposure_osm(request: Request, category: str = Query("all")) -> dict[str, Any]:
    rep = _store(request).get_osm_exposure(category=category)
    if rep is None:
        raise HTTPException(status_code=503, detail="OSM infrastructure cache not available")
    return rep


@router.get("/export/county-stats.csv")
def export_county_stats_csv(request: Request) -> Response:
    stats = _store(request).get_county_stats()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "adm2_pcode",
            "name_en",
            "name_fa",
            "area_sqkm",
            "desc_coverage_pct",
            "desc_median_mm_yr",
            "desc_min_mm_yr",
            "asc_coverage_pct",
            "asc_median_mm_yr",
            "asc_min_mm_yr",
            "vertical_coverage_pct",
            "vertical_median_mm_yr",
            "vertical_p05_mm_yr",
            "vertical_min_mm_yr",
            "east_west_median_mm_yr",
        ]
    )
    for row in stats:
        m = row["metrics"]
        d = m.get("desc_los_mm_yr", {})
        a = m.get("asc_los_mm_yr", {})
        v = m.get("vertical_mm_yr", {})
        ew = m.get("east_west_mm_yr", {})
        writer.writerow(
            [
                row["adm2_pcode"],
                row["name_en"],
                row["name_fa"],
                round(row["area_sqkm"], 2),
                d.get("valid_coverage_pct", 0.0),
                d.get("median", ""),
                d.get("min", ""),
                a.get("valid_coverage_pct", 0.0),
                a.get("median", ""),
                a.get("min", ""),
                v.get("valid_coverage_pct", 0.0),
                v.get("median", ""),
                v.get("p05", ""),
                v.get("min", ""),
                ew.get("median", ""),
            ]
        )
    content = ("\ufeff" + buf.getvalue()).encode("utf-8")
    return Response(
        content=content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="tso_tehran_county_stats_2026.csv"'},
    )


@router.get("/export/point-timeseries.csv")
def export_point_timeseries_csv(
    request: Request,
    lat: float = Query(..., ge=34.5, le=36.5),
    lon: float = Query(..., ge=50.0, le=53.6),
) -> Response:
    pt = _store(request).query_point(lat=lat, lon=lon)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["# Tehran Subsidence Observatory | Sentinel-1A/1D SBAS LOS Displacement Time Series"])
    writer.writerow([f"# Coordinate: lat={pt['lat']}, lon={pt['lon']} | Vertical mm/yr={pt['metrics']['vertical_mm_yr']}"])
    writer.writerow(["geometry", "date_utc", "cumulative_los_displacement_mm", "burst_ids"])
    for item in pt["descending_series"]:
        writer.writerow(["DESCENDING", item["date"], item["displacement_mm"], ";".join(item["burst_ids"])])
    for item in pt["ascending_series"]:
        writer.writerow(["ASCENDING", item["date"], item["displacement_mm"], ";".join(item["burst_ids"])])
    return Response(
        content=buf.getvalue().encode("utf-8"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="tso_timeseries_{pt["lat"]:.4f}_{pt["lon"]:.4f}.csv"'},
    )


@router.get("/export/raster/{layer}.tif")
def export_raster_tif(layer: str, request: Request) -> Response:
    try:
        data, fname = _store(request).export_raster_with_metadata(layer)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(
        content=data,
        media_type="image/tiff",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )
