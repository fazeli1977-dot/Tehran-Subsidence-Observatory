from __future__ import annotations

import csv
import gzip
import io
import json
from pathlib import Path

import h5py
import numpy as np

from tso.api.raster_service import LAYER_SPECS, ObservatoryStore


def _pack_int16_gz(stack: np.ndarray, scales: list[float]) -> bytes:
    out = np.full(stack.shape, -32768, dtype="<i2")
    for idx, sc in enumerate(scales):
        a = stack[idx]
        m = np.isfinite(a)
        out[idx, m] = np.clip(np.round(a[m] * sc), -32767, 32767).astype("<i2")
    return gzip.compress(out.tobytes(), compresslevel=9)


def build_demo(root: Path) -> None:
    st = ObservatoryStore(root)
    out = root / "web" / "demo-public" / "demo"
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    (out / "exports").mkdir(parents=True, exist_ok=True)

    summary = st.get_province_summary()
    cstats = st.get_county_stats()
    meta = st.get_processing_metadata()
    ov = {
        "title_en": "Tehran Subsidence Observatory",
        "title_fa": "??????? ??????? ???? ????? ?????",
        "boundary_source": "OCHA HDX Iran COD-AB (IR028 - 16 Counties, 13,613.39 km2)",
        "active_window": {
            "start_date": meta["start_date"],
            "end_date": meta["end_date"],
            "label_en": "2026 Monitoring Epoch (Sentinel-1A -> Sentinel-1D IW TOPS Handoff)",
            "label_fa": "???? ??? ???? (????? ?????? ??????-1A ? ??????-1D ?? ???? TOPS)",
        },
        "coverage": {
            "total_counties": len(cstats),
            "counties_with_desc": sum(1 for c in cstats if c["metrics"].get("desc_los_mm_yr", {}).get("valid_pixels", 0) > 0),
            "counties_with_2d_vertical": sum(1 for c in cstats if c["metrics"].get("vertical_mm_yr", {}).get("valid_pixels", 0) > 0),
            "desc_bursts_active": meta["desc_bursts_active"],
            "asc_bursts_active": meta["asc_bursts_active"],
            "desc_province_pct": summary["mosaic_summary"]["DESCENDING"]["valid_province_pct"],
            "asc_province_pct": summary["mosaic_summary"]["ASCENDING"]["valid_province_pct"],
        },
        "province_summary": summary,
        "pilot_highres_summary": st.get_pilot_summary(),
        "scientific_notes": [],
    }
    (out / "overview.json").write_text(json.dumps(ov, ensure_ascii=False), encoding="utf-8")
    (out / "layers.json").write_text(json.dumps({"layers": st.list_layers()}, ensure_ascii=False), encoding="utf-8")
    (out / "counties.json").write_text(json.dumps(st.get_enriched_counties_fc(), ensure_ascii=False), encoding="utf-8")
    (out / "climate.json").write_text(json.dumps(st.get_climate(), ensure_ascii=False), encoding="utf-8")

    osm_all = st.get_osm_exposure("all") or {}
    (out / "osm.json").write_text(json.dumps(osm_all, ensure_ascii=False), encoding="utf-8")
    top_by_cat = {cat: (st.get_osm_exposure(cat) or {}).get("top_exposed_features", []) for cat in ("all", "motorway", "trunk", "rail", "subway", "hospital", "substation", "aeroway")}
    (out / "osm_top_by_cat.json").write_text(json.dumps(top_by_cat, ensure_ascii=False), encoding="utf-8")

    for k in LAYER_SPECS:
        (out / "overlays" / f"{k}.png").write_bytes(st.render_overlay_png(k))
        tif_bytes, _ = st.export_raster_with_metadata(k)
        (out / "exports" / f"{k}.tif").write_bytes(tif_bytes)

    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["adm2_pcode", "name_en", "name_fa", "area_sqkm", "desc_coverage_pct", "desc_median_mm_yr", "desc_min_mm_yr", "asc_coverage_pct", "asc_median_mm_yr", "asc_min_mm_yr", "vertical_coverage_pct", "vertical_median_mm_yr", "vertical_p05_mm_yr", "vertical_min_mm_yr", "east_west_median_mm_yr"])
    for row in cstats:
        m = row["metrics"]
        d, a, v, ew = m.get("desc_los_mm_yr", {}), m.get("asc_los_mm_yr", {}), m.get("vertical_mm_yr", {}), m.get("east_west_mm_yr", {})
        w.writerow([row["adm2_pcode"], row["name_en"], row["name_fa"], round(row["area_sqkm"], 2), d.get("valid_coverage_pct", 0.0), d.get("median", ""), d.get("min", ""), a.get("valid_coverage_pct", 0.0), a.get("median", ""), a.get("min", ""), v.get("valid_coverage_pct", 0.0), v.get("median", ""), v.get("p05", ""), v.get("min", ""), ew.get("median", "")])
    (out / "exports" / "county_stats.csv").write_bytes(("\ufeff" + buf.getvalue()).encode("utf-8"))

    coords = [(35.532, 51.231), (35.505, 51.145), (35.642, 51.035), (35.648, 51.318), (35.710, 51.360)]
    coords += [(h["lat"], h["lon"]) for h in osm_all.get("top_exposed_features", [])]
    presets = [st.query_point(lat=lat, lon=lon) for lat, lon in coords]
    (out / "point_presets.json").write_text(json.dumps(presets, ensure_ascii=False), encoding="utf-8")

    mstep = 2
    band_files = [
        ("vertical_mm_yr", "vertical_velocity_mm_yr.cog.tif", 10.0),
        ("vertical_std_mm_yr", "vertical_std_mm_yr.cog.tif", 10.0),
        ("east_west_mm_yr", "east_west_velocity_mm_yr.cog.tif", 10.0),
        ("east_west_std_mm_yr", "east_west_std_mm_yr.cog.tif", 10.0),
        ("desc_los_mm_yr", "desc_los_velocity_mm_yr.cog.tif", 10.0),
        ("desc_los_std_mm_yr", "desc_los_std_mm_yr.cog.tif", 10.0),
        ("desc_temporal_coherence", "desc_temporal_coherence.cog.tif", 1000.0),
        ("asc_los_mm_yr", "asc_los_velocity_mm_yr.cog.tif", 10.0),
        ("asc_los_std_mm_yr", "asc_los_std_mm_yr.cog.tif", 10.0),
        ("asc_temporal_coherence", "asc_temporal_coherence.cog.tif", 1000.0),
    ]
    ref = st._get_raster("desc_los_velocity_mm_yr.cog.tif")
    rows, cols = ref["shape"]
    tr = ref["transform"]
    m_stack = np.stack([st._get_raster(fn)["array"][::mstep, ::mstep] for _, fn, _ in band_files], axis=0)
    (out / "point_metrics.binz").write_bytes(_pack_int16_gz(m_stack, [sc for _, _, sc in band_files]))

    sstep = 3
    sr, sc = (rows + sstep - 1) // sstep, (cols + sstep - 1) // sstep
    desc_dates, asc_dates = set(), set()
    with h5py.File(st.h5_path, "r") as hf:
        for grp in hf["bursts"].values():
            ds = [(d.decode("utf-8") if isinstance(d, bytes) else str(d))[:10] for d in grp["dates_iso"][:]]
            (desc_dates if str(grp.attrs["direction"]) == "DESCENDING" else asc_dates).update(ds)
        desc_dates_l, asc_dates_l = sorted(desc_dates), sorted(asc_dates)
        d_idx = {d: i for i, d in enumerate(desc_dates_l)}
        a_idx = {d: i for i, d in enumerate(asc_dates_l)}
        sum_ts = np.zeros((len(desc_dates_l) + len(asc_dates_l), sr, sc), dtype=np.float64)
        w_ts = np.zeros_like(sum_ts)
        for grp in hf["bursts"].values():
            r0, r1, c0, c1 = int(grp.attrs["r0"]), int(grp.attrs["r1"]), int(grp.attrs["c0"]), int(grp.attrs["c1"])
            sub_r0 = ((r0 + sstep - 1) // sstep) * sstep
            sub_c0 = ((c0 + sstep - 1) // sstep) * sstep
            lr = slice(sub_r0 - r0, r1 - r0, sstep)
            lc = slice(sub_c0 - c0, c1 - c0, sstep)
            tc = grp["temporal_coherence"][lr, lc].astype(np.float64)
            ts = grp["timeseries_mm"][:, lr, lc].astype(np.float64)
            ok = np.isfinite(tc) & (tc >= 0.72) & np.all(np.isfinite(ts), axis=0)
            gr0, gr1 = sub_r0 // sstep, sub_r0 // sstep + tc.shape[0]
            gc0, gc1 = sub_c0 // sstep, sub_c0 // sstep + tc.shape[1]
            is_desc = str(grp.attrs["direction"]) == "DESCENDING"
            dates = [(d.decode("utf-8") if isinstance(d, bytes) else str(d))[:10] for d in grp["dates_iso"][:]]
            w = np.where(ok, np.maximum(tc, 0.1), 0.0)
            for k_ep, dt_s in enumerate(dates):
                ti = d_idx[dt_s] if is_desc else len(desc_dates_l) + a_idx[dt_s]
                sum_ts[ti, gr0:gr1, gc0:gc1] += np.where(ok, ts[k_ep] * w, 0.0)
                w_ts[ti, gr0:gr1, gc0:gc1] += w
    series_arr = np.where(w_ts > 0, sum_ts / np.maximum(w_ts, 1e-6), np.nan)
    (out / "point_series.binz").write_bytes(_pack_int16_gz(series_arr, [10.0] * series_arr.shape[0]))

    gmeta = {
        "rows": rows, "cols": cols,
        "origin_lon": float(tr.c), "origin_lat": float(tr.f), "px_lon": float(tr.a), "px_lat": float(tr.e),
        "metrics_step": mstep, "metrics_shape": list(m_stack.shape[1:]),
        "metrics_bands": [[k, sc] for k, _, sc in band_files],
        "series_step": sstep, "series_shape": [sr, sc],
        "desc_dates": desc_dates_l, "asc_dates": asc_dates_l,
    }
    (out / "point_grid_meta.json").write_text(json.dumps(gmeta), encoding="utf-8")
    total_mb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"Built static demo in {out} | total={total_mb:.2f} MB | metrics={ (out/'point_metrics.binz').stat().st_size/1024:.1f} KB | series={ (out/'point_series.binz').stat().st_size/1024:.1f} KB")


if __name__ == "__main__":
    build_demo(Path(__file__).resolve().parents[1])
