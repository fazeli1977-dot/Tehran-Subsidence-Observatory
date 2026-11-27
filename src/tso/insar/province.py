from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.transform import Affine, from_origin
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import map_coordinates, uniform_filter
from shapely.geometry import shape
from shapely.ops import unary_union

from tso.adapters.boundaries import BoundaryAdapter
from tso.adapters.cdse import BurstItem, CDSEAdapter
from tso.adapters.dem import CopernicusDemAdapter
from tso.config import Settings
from tso.insar.native_tops import (
    SPEED_OF_LIGHT_MPS,
    _block_mean,
    compute_los_unit_vectors,
    compute_tops_ramp_phase,
    forward_geolocate_radar_grid,
    goldstein_filter,
    load_burst_meta,
    load_orbit_eof,
    lonlat_height_to_ecef,
    orbit_speed_at_mid_burst,
    read_burst_slc,
    run_snaphu_unwrap,
    solve_zero_doppler_ecef,
)
from tso.insar.pilot import (
    _ensure_poeorb_file,
    mosaic_dem_for_bounds,
)
from tso.insar.sbas import (
    build_sbas_network,
    compute_closure_stats,
    invert_sbas_wls,
    remove_stack_ramp_and_topo_common,
    select_reference_point,
)
from tso.insar.snap import SENTINEL1_C_WAVELENGTH_M, find_snaphu_exe
from tso.metadata.provenance import (
    OutputProductRecord,
    RunManifest,
    save_manifest,
    sha256_file,
    utc_now_iso,
)
from tso.products.cog import write_cog
from tso.qc.metrics import phase_to_los_mm


@dataclass
class ProvinceGridSpec:
    west: float
    south: float
    east: float
    north: float
    pixel_deg: float
    rows: int
    cols: int
    transform: Affine
    lon_vec: np.ndarray
    lat_vec: np.ndarray
    province_mask: np.ndarray


_ORBIT_QUERY_CACHE: dict[tuple[str, str], dict[str, Any] | None] = {}


def _cached_find_orbit(cdse: CDSEAdapter, platform: str, start_time: str) -> dict[str, Any] | None:
    key = (platform, start_time[:13])
    if key not in _ORBIT_QUERY_CACHE:
        _ORBIT_QUERY_CACHE[key] = cdse.find_orbit_file(platform, start_time, orbit_type="AUX_POEORB")
    return _ORBIT_QUERY_CACHE[key]


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def build_province_grid(
    province_geojson: Path,
    pixel_deg: float = 0.001,
    pad_deg: float = 0.01,
) -> ProvinceGridSpec:
    fc = json.loads(province_geojson.read_text(encoding="utf-8"))
    geoms = [shape(f["geometry"]) for f in fc["features"]]
    prov_geom = unary_union(geoms)
    minx, miny, maxx, maxy = prov_geom.bounds

    west = float(np.floor((minx - pad_deg) / pixel_deg) * pixel_deg)
    south = float(np.floor((miny - pad_deg) / pixel_deg) * pixel_deg)
    east = float(np.ceil((maxx + pad_deg) / pixel_deg) * pixel_deg)
    north = float(np.ceil((maxy + pad_deg) / pixel_deg) * pixel_deg)

    cols = int(np.ceil((east - west) / pixel_deg))
    rows = int(np.ceil((north - south) / pixel_deg))
    east = west + cols * pixel_deg
    south = north - rows * pixel_deg
    transform = from_origin(west, north, pixel_deg, pixel_deg)

    lon_vec = west + (np.arange(cols, dtype=np.float64) + 0.5) * pixel_deg
    lat_vec = north - (np.arange(rows, dtype=np.float64) + 0.5) * pixel_deg
    mask = geometry_mask(geoms, out_shape=(rows, cols), transform=transform, invert=True)

    return ProvinceGridSpec(
        west=west,
        south=south,
        east=east,
        north=north,
        pixel_deg=pixel_deg,
        rows=rows,
        cols=cols,
        transform=transform,
        lon_vec=lon_vec,
        lat_vec=lat_vec,
        province_mask=mask,
    )


def discover_province_bursts(
    settings: Settings,
    province_geojson: Path,
    search_start_iso: str = "2026-09-01T00:00:00Z",
    search_end_iso: str = "2026-11-26T00:00:00Z",
    min_coverage_frac: float = 0.999,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Query CDSE over IR028 and compute minimal greedy set-cover burst roster per orbit direction."""
    cache_file = settings.resolve_path(settings.paths.cache_dir) / "province_bursts_ir028.json"
    if cache_file.exists() and not force_refresh:
        return json.loads(cache_file.read_text(encoding="utf-8"))

    fc = json.loads(province_geojson.read_text(encoding="utf-8"))
    prov_geom = unary_union([shape(f["geometry"]) for f in fc["features"]])
    prov_area = max(prov_geom.area, 1e-12)
    aoi_wkt = prov_geom.convex_hull.wkt

    cdse = CDSEAdapter(
        odata_base=settings.sources.cdse.odata_base,
        token_url=settings.sources.cdse.token_url,
    )

    result: dict[str, Any] = {
        "province_pcode": settings.aoi.province_pcode,
        "generated_at": utc_now_iso(),
        "directions": {},
    }

    for direction in ("DESCENDING", "ASCENDING"):
        flt = (
            "OperationalMode eq 'IW' "
            "and ParentProductType eq 'IW_SLC__1S' "
            f"and OrbitDirection eq '{direction}' "
            "and PolarisationChannels eq 'VV' "
            f"and ContentDate/Start ge {search_start_iso} "
            f"and ContentDate/Start lt {search_end_iso} "
            f"and OData.CSC.Intersects(area=geography'SRID=4326;{aoi_wkt}')"
        )
        raw_items = cdse._odata_get_all("Bursts", flt)

        by_key: dict[tuple[int, str, int], dict[str, Any]] = {}
        for item in raw_items:
            rel_orb = int(item["RelativeOrbitNumber"])
            swath = str(item["SwathIdentifier"])
            bid = int(item["BurstId"])
            key = (rel_orb, swath, bid)
            g = shape(item["GeoFootprint"])
            inter = g.intersection(prov_geom)
            if inter.is_empty or inter.area <= 1e-8:
                continue
            if key not in by_key:
                by_key[key] = {
                    "orbit_direction": direction,
                    "relative_orbit": rel_orb,
                    "swath": swath,
                    "burst_id": bid,
                    "geom": inter,
                    "bounds": list(g.bounds),
                }
            else:
                merged = by_key[key]["geom"].union(inter)
                by_key[key]["geom"] = merged
                b_old = by_key[key]["bounds"]
                b_new = g.bounds
                by_key[key]["bounds"] = [
                    min(b_old[0], b_new[0]),
                    min(b_old[1], b_new[1]),
                    max(b_old[2], b_new[2]),
                    max(b_old[3], b_new[3]),
                ]

        candidates = list(by_key.values())
        covered = unary_union([])
        selected: list[dict[str, Any]] = []
        remaining = list(candidates)

        while remaining and (covered.area / prov_area) < min_coverage_frac:
            best_idx = -1
            best_gain = 0.0
            for idx, cand in enumerate(remaining):
                gain = cand["geom"].difference(covered).area
                if gain > best_gain + 1e-10:
                    best_gain = gain
                    best_idx = idx
            if best_idx < 0 or best_gain <= 1e-8:
                break
            chosen = remaining.pop(best_idx)
            covered = chosen["geom"] if covered.is_empty else covered.union(chosen["geom"])
            selected.append({
                "orbit_direction": chosen["orbit_direction"],
                "relative_orbit": chosen["relative_orbit"],
                "swath": chosen["swath"],
                "burst_id": chosen["burst_id"],
                "bounds": [round(x, 5) for x in chosen["bounds"]],
                "cum_coverage_frac": round(covered.area / prov_area, 6),
            })

        result["directions"][direction] = {
            "candidate_count": len(candidates),
            "selected_count": len(selected),
            "coverage_frac": round(covered.area / prov_area, 6),
            "tracks": sorted({int(s["relative_orbit"]) for s in selected}),
            "bursts": selected,
        }

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _process_pair_task(args: tuple[Any, ...]) -> tuple[str, float]:
    (
        cpath1_str,
        cpath2_str,
        pfile_str,
        pair_work_str,
        log_file_str,
        snaphu_exe_str,
        wavelength_m,
        n_az_looks,
        n_rg_looks,
        date1,
        date2,
        dt_days,
    ) = args
    pfile = Path(pfile_str)
    if pfile.exists():
        d = np.load(pfile)
        return f"{date1}->{date2}", float(np.nanmean(d["coh"]))

    d1 = np.load(cpath1_str)
    d2 = np.load(cpath2_str)
    v12 = d1["valid"] & d2["valid"]
    c1 = d1["slc"]
    c2 = d2["slc"]
    dr_12 = d2["dr_m"].astype(np.float64) - d1["dr_m"].astype(np.float64)
    geom_ph = (4.0 * np.pi / float(wavelength_m)) * dr_12
    ifg_full = (c1 * np.conj(c2)) * np.exp(+1j * np.where(v12, geom_ph, 0.0)).astype(np.complex64)

    ifg_ml = _block_mean(ifg_full, n_az_looks, n_rg_looks).astype(np.complex64)
    i1_ml = _block_mean((np.abs(c1) ** 2).astype(np.float32), n_az_looks, n_rg_looks)
    i2_ml = _block_mean((np.abs(c2) ** 2).astype(np.float32), n_az_looks, n_rg_looks)

    num_re = uniform_filter(ifg_ml.real.astype(np.float64), size=(5, 11), mode="nearest")
    num_im = uniform_filter(ifg_ml.imag.astype(np.float64), size=(5, 11), mode="nearest")
    den_1 = np.maximum(uniform_filter(i1_ml.astype(np.float64), size=(5, 11), mode="nearest"), 0.0)
    den_2 = np.maximum(uniform_filter(i2_ml.astype(np.float64), size=(5, 11), mode="nearest"), 0.0)
    coh_ml = np.clip(np.hypot(num_re, num_im) / np.maximum(np.sqrt(den_1 * den_2), 1e-12), 0.0, 1.0).astype(np.float32)

    v_ml = _block_mean(v12.astype(np.float32), n_az_looks, n_rg_looks) > 0.5
    ifg_ml = np.where(v_ml, ifg_ml, np.nan + 0j)
    coh_ml = np.where(v_ml, coh_ml, np.nan)

    ifg_filt = goldstein_filter(ifg_ml, alpha=0.65, patch_size=32, overlap=16)
    unw_rad = run_snaphu_unwrap(
        ifg_filt,
        coh_ml,
        snaphu_exe=Path(snaphu_exe_str),
        work_dir=Path(pair_work_str),
        log_file=Path(log_file_str),
        n_rg_looks=n_rg_looks,
        n_az_looks=n_az_looks,
    )
    unw_rad = np.where(v_ml, unw_rad, np.nan).astype(np.float32)
    mcoh = float(np.nanmean(coh_ml))
    np.savez(pfile, unw_rad=unw_rad, coh=coh_ml.astype(np.float32))
    return f"{date1}->{date2} ({dt_days:.0f}d)", mcoh


def _extract_province_dem_interpolator(
    settings: Settings,
    bounds: tuple[float, float, float, float],
    out_dem_tif: Path,
) -> tuple[RegularGridInterpolator, np.ndarray, np.ndarray, float, Any]:
    dem_adapter = CopernicusDemAdapter(
        cache_dir=settings.resolve_path(settings.paths.cache_dir) / "dem",
        cog_s3_base=settings.sources.copernicus_dem.cog_s3_base,
    )
    dem_recs = dem_adapter.ensure_tiles_for_bbox(bounds)
    if not out_dem_tif.exists():
        mosaic_dem_for_bounds(
            [Path(r.local_path) for r in dem_recs if r.local_path],
            bounds=bounds,
            out_tif=out_dem_tif,
        )
    with rasterio.open(out_dem_tif) as dem_src:
        dem_arr = dem_src.read(1).astype(np.float64)
        dem_nodata = dem_src.nodata if dem_src.nodata is not None else -32768.0
        dem_arr = np.where(np.isfinite(dem_arr) & (dem_arr > -1000.0) & (dem_arr != dem_nodata), dem_arr, np.nan)
        lon_vec = dem_src.transform.c + (np.arange(dem_src.width, dtype=np.float64) + 0.5) * dem_src.transform.a
        lat_vec = dem_src.transform.f + (np.arange(dem_src.height, dtype=np.float64) + 0.5) * dem_src.transform.e
        dem_bounds = dem_src.bounds

    lat_asc = lat_vec[::-1] if lat_vec[0] > lat_vec[-1] else lat_vec
    dem_asc = dem_arr[::-1, :] if lat_vec[0] > lat_vec[-1] else dem_arr
    h_med = float(np.nanmedian(dem_asc)) if np.any(np.isfinite(dem_asc)) else 1100.0
    dem_interp = RegularGridInterpolator((lat_asc, lon_vec), dem_asc, method="linear", bounds_error=False, fill_value=np.nan)
    return dem_interp, lon_vec, lat_asc, h_med, dem_bounds


def prepare_burst_inputs(
    settings: Settings,
    orbit_direction: str,
    relative_orbit: int,
    swath: str,
    burst_id: int,
    start_iso: str,
    end_iso: str,
    max_epochs: int = 10,
    platform_filter: str | None = None,
    epoch_downsample_target: int | None = None,
) -> tuple[list[BurstItem], list[Path], list[Path]]:
    """Search CDSE, select uniformly spaced POEORB-ready epochs, and download ZIPs + EOFs."""
    burst_tag = f"{orbit_direction[:3]}_{relative_orbit:03d}_{swath}_{burst_id}"
    raw_dir = settings.resolve_path(settings.paths.raw_dir) / "sentinel1" / "province" / burst_tag
    orb_dir = settings.resolve_path(settings.paths.raw_dir) / "orbits"
    raw_dir.mkdir(parents=True, exist_ok=True)
    orb_dir.mkdir(parents=True, exist_ok=True)

    cdse = CDSEAdapter(odata_base=settings.sources.cdse.odata_base, token_url=settings.sources.cdse.token_url)
    bursts = cdse.search_bursts(
        burst_id=burst_id,
        swath=swath,
        orbit_direction=orbit_direction,
        relative_orbit=relative_orbit,
        polarization=settings.pilot.polarization,
        start_iso=start_iso,
        end_iso=end_iso,
    )
    bursts.sort(key=lambda b: b.start_time)
    if platform_filter:
        bursts = [b for b in bursts if b.platform == platform_filter]

    seen_dates: set[str] = set()
    eligible: list[BurstItem] = []
    for b in bursts:
        day = b.start_time[:10]
        if day in seen_dates:
            continue
        if _cached_find_orbit(cdse, b.platform, b.start_time) is not None:
            eligible.append(b)
            seen_dates.add(day)

    if epoch_downsample_target and len(eligible) > epoch_downsample_target:
        idx_sel = np.linspace(0, len(eligible) - 1, epoch_downsample_target, dtype=int)
        eligible = [eligible[i] for i in sorted(set(idx_sel.tolist()))]
    elif len(eligible) > max_epochs:
        idx_sel = np.linspace(0, len(eligible) - 1, max_epochs, dtype=int)
        eligible = [eligible[i] for i in sorted(set(idx_sel.tolist()))]

    if len(eligible) < 4:
        raise RuntimeError(f"{burst_tag}: too few epochs with AUX_POEORB ({len(eligible)})")

    t0 = time.perf_counter()
    print(f"[{burst_tag}] {len(eligible)} epochs ({eligible[0].start_time[:10]} -> {eligible[-1].start_time[:10]})", flush=True)
    token = cdse.fetch_access_token(settings.credentials.cdse_username, settings.credentials.cdse_password)

    def _dl_burst(item: BurstItem) -> Path:
        local_cdse = CDSEAdapter(odata_base=settings.sources.cdse.odata_base, token_url=settings.sources.cdse.token_url)
        rec = local_cdse.download_burst_zip(item, raw_dir, settings.credentials.cdse_username, settings.credentials.cdse_password)
        return Path(rec.local_path or "")

    with ThreadPoolExecutor(max_workers=min(2, len(eligible))) as dl_pool:
        burst_zips = list(dl_pool.map(_dl_burst, eligible))

    orbit_eofs: list[Path] = []
    for b in eligible:
        eof_path, _ = _ensure_poeorb_file(cdse, b, orb_dir, token)
        orbit_eofs.append(eof_path)
    print(f"  [{burst_tag}] dl+orbit ready in {time.perf_counter() - t0:.1f}s", flush=True)
    return eligible, burst_zips, orbit_eofs


def run_burst_sbas_to_grid(
    settings: Settings,
    orbit_direction: str,
    relative_orbit: int,
    swath: str,
    burst_id: int,
    grid: ProvinceGridSpec,
    dem_interp: RegularGridInterpolator,
    h_med: float,
    start_iso: str,
    end_iso: str,
    out_npz: Path,
    interim_root: Path,
    max_epochs: int = 12,
    max_step: int = 2,
    max_temporal_days: float = 48.0,
    n_rg_looks: int = 20,
    n_az_looks: int = 5,
    workers: int = 4,
    cleanup_heavy: bool = True,
    prune_raw_zips: bool = True,
    platform_filter: str | None = None,
    epoch_downsample_target: int | None = None,
    preloaded_inputs: tuple[list[BurstItem], list[Path], list[Path]] | None = None,
) -> Path:
    """Process one burst SBAS stack directly onto its overlapping sub-window of ProvinceGridSpec."""
    if out_npz.exists():
        return out_npz

    snaphu_exe = find_snaphu_exe(settings.project_root)
    if snaphu_exe is None:
        raise FileNotFoundError("snaphu.exe not found")
    if not settings.credentials.cdse_username or not settings.credentials.cdse_password:
        raise ValueError("CDSE credentials missing in .env")

    burst_tag = f"{orbit_direction[:3]}_{relative_orbit:03d}_{swath}_{burst_id}"
    burst_work = interim_root / burst_tag
    coreg_dir = burst_work / "coreg"
    pairs_dir = burst_work / "pairs"
    logs_dir = burst_work / "logs"
    raw_dir = settings.resolve_path(settings.paths.raw_dir) / "sentinel1" / "province" / burst_tag
    orb_dir = settings.resolve_path(settings.paths.raw_dir) / "orbits"
    for d in (burst_work, coreg_dir, pairs_dir, logs_dir, raw_dir, orb_dir):
        d.mkdir(parents=True, exist_ok=True)

    if preloaded_inputs is not None:
        eligible, burst_zips, orbit_eofs = preloaded_inputs
    else:
        eligible, burst_zips, orbit_eofs = prepare_burst_inputs(
            settings=settings,
            orbit_direction=orbit_direction,
            relative_orbit=relative_orbit,
            swath=swath,
            burst_id=burst_id,
            start_iso=start_iso,
            end_iso=end_iso,
            max_epochs=max_epochs,
            platform_filter=platform_filter,
            epoch_downsample_target=epoch_downsample_target,
        )

    master_idx = len(eligible) // 2
    meta0 = load_burst_meta(burst_zips[master_idx])
    orb0 = load_orbit_eof(orbit_eofs[master_idx], meta0.burst_start_utc)

    c_lines = np.linspace(0, meta0.lines - 1, 72)
    c_samps = np.linspace(0, meta0.samples - 1, 128)
    lon_c, lat_c, h_c = forward_geolocate_radar_grid(meta0, orb0, c_lines, c_samps, dem_interp, h_init_m=h_med)
    ecefs_c = lonlat_height_to_ecef(lon_c, lat_c, h_c)
    _, r0_c = solve_zero_doppler_ecef(ecefs_c, orb0, t_init_s=0.5 * meta0.lines * meta0.azimuth_time_interval_s)

    scale_l = (len(c_lines) - 1) / max(1, meta0.lines - 1)
    scale_s = (len(c_samps) - 1) / max(1, meta0.samples - 1)
    fl = np.arange(meta0.lines, dtype=np.float32)[:, None] * np.float32(scale_l)
    fs = np.arange(meta0.samples, dtype=np.float32)[None, :] * np.float32(scale_s)
    coords_coarse = np.array([
        np.broadcast_to(fl, (meta0.lines, meta0.samples)),
        np.broadcast_to(fs, (meta0.lines, meta0.samples)),
    ])

    valid_master = np.zeros((meta0.lines, meta0.samples), dtype=bool)
    valid_master[
        meta0.first_valid_line : meta0.last_valid_line + 1,
        meta0.first_valid_sample : meta0.last_valid_sample + 1,
    ] = True

    t_coreg0 = time.perf_counter()
    coreg_files = [coreg_dir / f"coreg_{b.start_time[:10].replace('-', '')}.npz" for b in eligible]

    def _coreg_one(idx: int) -> None:
        cpath = coreg_files[idx]
        if cpath.exists():
            return
        if idx == master_idx:
            slc_m = np.where(valid_master, read_burst_slc(meta0), 0.0 + 0.0j).astype(np.complex64)
            dr0 = np.zeros((meta0.lines, meta0.samples), dtype=np.float32)
            np.savez(cpath, slc=slc_m, dr_m=dr0, valid=valid_master)
            return

        mk = load_burst_meta(burst_zips[idx])
        ok = load_orbit_eof(orbit_eofs[idx], mk.burst_start_utc)
        tk_c, rk_c = solve_zero_doppler_ecef(ecefs_c, ok, t_init_s=0.5 * mk.lines * mk.azimuth_time_interval_s)
        lk_c = tk_c / mk.azimuth_time_interval_s
        sk_c = ((2.0 * rk_c / SPEED_OF_LIGHT_MPS) - mk.slant_range_time_s) * mk.range_sampling_rate_hz
        dr_c = r0_c - rk_c

        lk_full = map_coordinates(lk_c.astype(np.float32), coords_coarse, order=1, mode="nearest")
        sk_full = map_coordinates(sk_c.astype(np.float32), coords_coarse, order=1, mode="nearest")
        dr_full = map_coordinates(dr_c.astype(np.float64), coords_coarse.astype(np.float64), order=1, mode="nearest").astype(np.float32)

        v_sat_mps = orbit_speed_at_mid_burst(mk, ok)
        slc_k = read_burst_slc(mk)
        l_grid = np.arange(mk.lines, dtype=np.float64)[:, None]
        s_grid = np.arange(mk.samples, dtype=np.float64)[None, :]
        ramp_src = compute_tops_ramp_phase(mk, l_grid, s_grid, v_sat_mps=v_sat_mps)
        slc_deramp = slc_k * np.exp(-1j * ramp_src).astype(np.complex64)

        in_b = (lk_full >= 1.0) & (lk_full <= mk.lines - 2.0) & (sk_full >= 1.0) & (sk_full <= mk.samples - 2.0)
        coords_k = np.array([lk_full, sk_full], dtype=np.float32)
        re_k = map_coordinates(slc_deramp.real, coords_k, order=3, mode="constant", cval=0.0)
        im_k = map_coordinates(slc_deramp.imag, coords_k, order=3, mode="constant", cval=0.0)
        slc_reg = (re_k + 1j * im_k).astype(np.complex64)
        slc_reg *= np.exp(1j * compute_tops_ramp_phase(mk, lk_full, sk_full, v_sat_mps=v_sat_mps)).astype(np.complex64)

        v_k = valid_master & in_b
        np.savez(cpath, slc=np.where(v_k, slc_reg, 0.0 + 0.0j).astype(np.complex64), dr_m=dr_full, valid=v_k)

    with ThreadPoolExecutor(max_workers=min(2, workers, len(eligible))) as cpool:
        list(cpool.map(_coreg_one, range(len(eligible))))
    print(f"  [{burst_tag}] coreg ({len(eligible)} epochs) done in {time.perf_counter() - t_coreg0:.1f}s", flush=True)

    acq_dts = [_parse_iso(b.start_time) for b in eligible]
    pairs, triangles = build_sbas_network(acq_dts, max_step=max_step, max_temporal_days=max_temporal_days)

    tasks: list[tuple[Any, ...]] = []
    pair_files: list[Path] = []
    for spec in pairs:
        pfile = pairs_dir / f"pair_{spec.date1}_{spec.date2}.npz"
        pair_files.append(pfile)
        tasks.append((
            str(coreg_files[spec.idx1]),
            str(coreg_files[spec.idx2]),
            str(pfile),
            str(pairs_dir / f"snaphu_{spec.date1}_{spec.date2}"),
            str(logs_dir / f"snaphu_{spec.date1}_{spec.date2}.log"),
            str(snaphu_exe),
            float(meta0.wavelength_m),
            int(n_az_looks),
            int(n_rg_looks),
            spec.date1,
            spec.date2,
            float(spec.dt_days),
        ))

    t_pairs0 = time.perf_counter()
    if workers > 1 and len(tasks) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            list(pool.map(_process_pair_task, tasks))
    else:
        for t in tasks:
            _process_pair_task(t)
    print(f"  [{burst_tag}] {len(tasks)} pairs unwrapped in {time.perf_counter() - t_pairs0:.1f}s", flush=True)

    # Geocode directly onto intersecting ProvinceGridSpec sub-window
    b_west, b_east = float(np.nanmin(lon_c)), float(np.nanmax(lon_c))
    b_south, b_north = float(np.nanmin(lat_c)), float(np.nanmax(lat_c))
    col_idx = np.where((grid.lon_vec >= b_west) & (grid.lon_vec <= b_east))[0]
    row_idx = np.where((grid.lat_vec >= b_south) & (grid.lat_vec <= b_north))[0]
    if col_idx.size < 4 or row_idx.size < 4:
        raise RuntimeError(f"{burst_tag}: burst does not intersect province grid")

    r0, r1 = int(row_idx[0]), int(row_idx[-1]) + 1
    c0, c1 = int(col_idx[0]), int(col_idx[-1]) + 1
    gx, gy = np.meshgrid(grid.lon_vec[c0:c1], grid.lat_vec[r0:r1])

    h_geo = dem_interp(np.column_stack([gy.ravel(), gx.ravel()])).reshape(gx.shape)
    valid_dem_geo = np.isfinite(h_geo)
    h_filled = np.where(valid_dem_geo, h_geo, h_med)
    ecefs_geo = lonlat_height_to_ecef(gx, gy, h_filled)
    t_geo, r_geo = solve_zero_doppler_ecef(ecefs_geo, orb0, t_init_s=0.5 * meta0.lines * meta0.azimuth_time_interval_s)
    e_east, e_north, e_up = compute_los_unit_vectors(orb0, t_geo, gx, gy, h_filled)

    ml_y = ((t_geo / meta0.azimuth_time_interval_s) - 0.5 * (n_az_looks - 1)) / float(n_az_looks)
    ml_x = ((((2.0 * r_geo / SPEED_OF_LIGHT_MPS) - meta0.slant_range_time_s) * meta0.range_sampling_rate_hz) - 0.5 * (n_rg_looks - 1)) / float(n_rg_looks)
    ml_coords = np.array([ml_y, ml_x], dtype=np.float32)

    dy_m = grid.pixel_deg * 111320.0
    dx_m = grid.pixel_deg * 111320.0 * np.cos(np.deg2rad(np.nanmean(grid.lat_vec[r0:r1])))
    dh_dy, dh_dx = np.gradient(h_filled, dy_m, dx_m)
    slope_deg = np.rad2deg(np.arctan(np.hypot(dh_dx, dh_dy)))

    sub_rows, sub_cols = r1 - r0, c1 - c0
    m_pairs = len(pair_files)
    raw_disp_stack = np.full((m_pairs, sub_rows, sub_cols), np.nan, dtype=np.float32)
    coh_stack = np.full((m_pairs, sub_rows, sub_cols), np.nan, dtype=np.float32)

    for p_idx, pfile in enumerate(pair_files):
        pdata = np.load(pfile)
        unw_ml = pdata["unw_rad"]
        coh_ml = pdata["coh"]
        v_ml = np.isfinite(unw_ml) & np.isfinite(coh_ml)
        in_ml = (
            valid_dem_geo
            & (ml_y >= 0.0)
            & (ml_y <= unw_ml.shape[0] - 1.0)
            & (ml_x >= 0.0)
            & (ml_x <= unw_ml.shape[1] - 1.0)
        )
        u_g = map_coordinates(np.where(v_ml, unw_ml, 0.0).astype(np.float32), ml_coords, order=1, mode="constant", cval=np.nan)
        c_g = map_coordinates(np.where(v_ml, coh_ml, 0.0).astype(np.float32), ml_coords, order=1, mode="constant", cval=np.nan)
        v_g = map_coordinates(v_ml.astype(np.float32), ml_coords, order=1, mode="constant", cval=0.0) > 0.95

        mask_g = in_ml & v_g & np.isfinite(u_g) & np.isfinite(c_g) & (slope_deg <= settings.province.slope_mask_deg)
        u_g = np.where(mask_g, u_g, np.nan)
        c_g = np.where(mask_g, c_g, np.nan)

        raw_disp_stack[p_idx] = phase_to_los_mm(u_g, wavelength_m=meta0.wavelength_m, sign=-1)
        coh_stack[p_idx] = c_g

    disp_stack, _ = remove_stack_ramp_and_topo_common(
        raw_disp_stack,
        coh_stack,
        pairs=pairs,
        acq_datetimes=acq_dts,
        elevation_m=h_geo,
        slope_deg=slope_deg,
        min_coh=0.50,
    )
    phase_stack = disp_stack * np.float32(-4.0 * np.pi / (meta0.wavelength_m * 1000.0))

    ref_info = select_reference_point(
        disp_stack, coh_stack, lon_grid=gx, lat_grid=gy, slope_deg=slope_deg, min_mean_coh=0.60, max_slope_deg=12.0
    )
    disp_ref = disp_stack - disp_stack[:, ref_info.row : ref_info.row + 1, ref_info.col : ref_info.col + 1]
    phase_ref = phase_stack - phase_stack[:, ref_info.row : ref_info.row + 1, ref_info.col : ref_info.col + 1]

    closure_stats = compute_closure_stats(phase_ref, triangles, min_abs_coh_mask=np.all(coh_stack >= 0.35, axis=0))
    inv = invert_sbas_wls(
        disp_ref,
        coh_stack,
        pairs,
        acq_dts,
        min_pair_coh=settings.province.min_pair_coherence_unw,
    )

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        r0=np.int32(r0),
        r1=np.int32(r1),
        c0=np.int32(c0),
        c1=np.int32(c1),
        velocity_mm_yr=inv["velocity_mm_yr"].astype(np.float32),
        velocity_std_mm_yr=inv["velocity_std_mm_yr"].astype(np.float32),
        temporal_coherence=inv["temporal_coherence"].astype(np.float32),
        timeseries_mm=inv["timeseries_mm"].astype(np.float32),
        dates_iso=np.array([b.start_time for b in eligible]),
        e_east=e_east.astype(np.float32),
        e_north=e_north.astype(np.float32),
        e_up=e_up.astype(np.float32),
        closure_rms_rad=np.float32(closure_stats.rms_closure_rad),
        ref_lon=np.float64(ref_info.lon),
        ref_lat=np.float64(ref_info.lat),
    )
    tmp_npz.replace(out_npz)

    # Verify loadability before cleaning heavy intermediates
    with np.load(out_npz) as chk:
        _ = chk["velocity_mm_yr"].shape

    if cleanup_heavy:
        shutil.rmtree(burst_work, ignore_errors=True)
    if prune_raw_zips:
        shutil.rmtree(raw_dir, ignore_errors=True)

    return out_npz


def harmonize_burst_mosaic(
    patches: list[dict[str, Any]],
    rows: int,
    cols: int,
    min_tie_coh: float = 0.70,
    min_overlap_pixels: int = 25,
    province_mask: np.ndarray | None = None,
    anchor_stable_zero: bool = False,
    min_pixel_tcoh: float = 0.72,
    max_pixel_std: float = 30.0,
) -> dict[str, Any]:
    """Solve WLS constant datum offsets across overlapping patches and inverse-variance blend."""
    n = len(patches)
    if n == 0:
        raise ValueError("No burst patches provided for mosaicking")

    # Build pairwise tie equations: (c_i - c_j) = -(median/weighted mean of v_i - v_j)
    A_rows: list[np.ndarray] = []
    b_vals: list[float] = []
    weights: list[float] = []

    for i in range(n):
        pi = patches[i]
        r0i, r1i, c0i, c1i = int(pi["r0"]), int(pi["r1"]), int(pi["c0"]), int(pi["c1"])
        for j in range(i + 1, n):
            pj = patches[j]
            r0 = max(r0i, int(pj["r0"]))
            r1 = min(r1i, int(pj["r1"]))
            c0 = max(c0i, int(pj["c0"]))
            c1 = min(c1i, int(pj["c1"]))
            if r1 <= r0 or c1 <= c0:
                continue

            vi = pi["velocity_mm_yr"][r0 - r0i : r1 - r0i, c0 - c0i : c1 - c0i]
            vj = pj["velocity_mm_yr"][r0 - int(pj["r0"]) : r1 - int(pj["r0"]), c0 - int(pj["c0"]) : c1 - int(pj["c0"])]
            ci = pi["temporal_coherence"][r0 - r0i : r1 - r0i, c0 - c0i : c1 - c0i]
            cj = pj["temporal_coherence"][r0 - int(pj["r0"]) : r1 - int(pj["r0"]), c0 - int(pj["c0"]) : c1 - int(pj["c0"])]

            valid_ov = (
                np.isfinite(vi)
                & np.isfinite(vj)
                & np.isfinite(ci)
                & np.isfinite(cj)
                & (ci >= min_tie_coh)
                & (cj >= min_tie_coh)
            )
            count = int(np.sum(valid_ov))
            if count < min_overlap_pixels:
                continue

            diff = (vi[valid_ov] - vj[valid_ov]).astype(np.float64)
            # Robust Huber-like trim around weighted median
            med = float(np.median(diff))
            mad = max(float(np.median(np.abs(diff - med))) * 1.4826, 2.0)
            inliers = np.abs(diff - med) <= 3.0 * mad
            delta = float(np.mean(diff[inliers])) if np.any(inliers) else med

            row = np.zeros(n, dtype=np.float64)
            row[i] = 1.0
            row[j] = -1.0
            A_rows.append(row)
            b_vals.append(-delta)
            weights.append(float(np.sum(inliers)) if np.any(inliers) else float(count))

    # Anchor gauge: pin patch 0 = 0 (or zero-mean when solving)
    anchor_row = np.zeros(n, dtype=np.float64)
    anchor_row[0] = 1.0
    A_rows.append(anchor_row)
    b_vals.append(0.0)
    weights.append(1.0)

    A = np.vstack(A_rows)
    b = np.asarray(b_vals, dtype=np.float64)
    w = np.sqrt(np.asarray(weights, dtype=np.float64))
    Aw = A * w[:, None]
    bw = b * w
    # Tiny ridge guarantees rank stability if an island patch exists
    offsets, _, _, _ = np.linalg.lstsq(Aw.T @ Aw + 1e-6 * np.eye(n), Aw.T @ bw, rcond=None)

    vel_num = np.zeros((rows, cols), dtype=np.float64)
    w_sum = np.zeros((rows, cols), dtype=np.float64)
    inv_var_sum = np.zeros((rows, cols), dtype=np.float64)
    tcoh_num = np.zeros((rows, cols), dtype=np.float64)
    ee_num = np.zeros((rows, cols), dtype=np.float64)
    en_num = np.zeros((rows, cols), dtype=np.float64)
    eu_num = np.zeros((rows, cols), dtype=np.float64)

    for k, p in enumerate(patches):
        r0, r1, c0, c1 = int(p["r0"]), int(p["r1"]), int(p["c0"]), int(p["c1"])
        v = p["velocity_mm_yr"].astype(np.float64) + float(offsets[k])
        s = np.maximum(p["velocity_std_mm_yr"].astype(np.float64), 2.0)
        tc = np.clip(p["temporal_coherence"].astype(np.float64), 0.0, 1.0)
        valid = np.isfinite(v) & np.isfinite(s) & np.isfinite(tc) & (tc >= min_pixel_tcoh) & (s <= max_pixel_std)

        wt = np.where(valid, (tc**2) / (s**2), 0.0)
        vel_num[r0:r1, c0:c1] += np.where(valid, v * wt, 0.0)
        w_sum[r0:r1, c0:c1] += wt
        inv_var_sum[r0:r1, c0:c1] += np.where(valid, 1.0 / (s**2), 0.0)
        tcoh_num[r0:r1, c0:c1] += np.where(valid, tc * wt, 0.0)
        ee_num[r0:r1, c0:c1] += np.where(valid, p["e_east"].astype(np.float64) * wt, 0.0)
        en_num[r0:r1, c0:c1] += np.where(valid, p["e_north"].astype(np.float64) * wt, 0.0)
        eu_num[r0:r1, c0:c1] += np.where(valid, p["e_up"].astype(np.float64) * wt, 0.0)

    has_data = w_sum > 0.0
    if province_mask is not None:
        has_data &= province_mask

    vel_out = np.where(has_data, vel_num / np.maximum(w_sum, 1e-12), np.nan).astype(np.float32)
    std_out = np.where(has_data, 1.0 / np.sqrt(np.maximum(inv_var_sum, 1e-12)), np.nan).astype(np.float32)
    tcoh_out = np.where(has_data, tcoh_num / np.maximum(w_sum, 1e-12), np.nan).astype(np.float32)
    ee_out = np.where(has_data, ee_num / np.maximum(w_sum, 1e-12), np.nan).astype(np.float32)
    en_out = np.where(has_data, en_num / np.maximum(w_sum, 1e-12), np.nan).astype(np.float32)
    eu_out = np.where(has_data, eu_num / np.maximum(w_sum, 1e-12), np.nan).astype(np.float32)

    global_shift = 0.0
    if anchor_stable_zero and np.any(has_data):
        stable = has_data & (tcoh_out >= 0.75) & (std_out <= np.nanpercentile(std_out[has_data], 60))
        if np.sum(stable) < 50:
            stable = has_data
        # Median of high-coherence background locks province datum without bias from extreme bowls
        bg_vals = vel_out[stable]
        med_all = float(np.nanmedian(bg_vals))
        quiet = np.abs(bg_vals - med_all) <= 10.0
        global_shift = -float(np.nanmedian(bg_vals[quiet])) if np.any(quiet) else -med_all
        vel_out = np.where(has_data, vel_out + np.float32(global_shift), np.nan).astype(np.float32)

    return {
        "velocity_mm_yr": vel_out,
        "velocity_std_mm_yr": std_out,
        "temporal_coherence": tcoh_out,
        "e_east": ee_out,
        "e_north": en_out,
        "e_up": eu_out,
        "patch_offsets_mm_yr": [round(float(x + global_shift), 4) for x in offsets],
        "tie_equations": len(A_rows) - 1,
    }


def decompose_los_to_2d(
    desc: dict[str, np.ndarray],
    asc: dict[str, np.ndarray],
    min_det: float = 0.15,
) -> dict[str, np.ndarray]:
    """Invert 2-geometry LOS rates (Desc + Asc) into East-West and Vertical velocity & 1-sigma std."""
    vd = desc["velocity_mm_yr"].astype(np.float64)
    va = asc["velocity_mm_yr"].astype(np.float64)
    sd = desc["velocity_std_mm_yr"].astype(np.float64)
    sa = asc["velocity_std_mm_yr"].astype(np.float64)
    eed = desc["e_east"].astype(np.float64)
    eud = desc["e_up"].astype(np.float64)
    eea = asc["e_east"].astype(np.float64)
    eua = asc["e_up"].astype(np.float64)

    det = eed * eua - eud * eea
    valid = (
        np.isfinite(vd)
        & np.isfinite(va)
        & np.isfinite(sd)
        & np.isfinite(sa)
        & np.isfinite(det)
        & (np.abs(det) >= min_det)
    )

    safe_det = np.where(valid, det, 1.0)
    v_e = np.where(valid, (eua * vd - eud * va) / safe_det, np.nan).astype(np.float32)
    v_u = np.where(valid, (-eea * vd + eed * va) / safe_det, np.nan).astype(np.float32)
    std_e = np.where(valid, np.hypot((eua / safe_det) * sd, (eud / safe_det) * sa), np.nan).astype(np.float32)
    std_u = np.where(valid, np.hypot((eea / safe_det) * sd, (eed / safe_det) * sa), np.nan).astype(np.float32)

    return {
        "east_west_velocity_mm_yr": v_e,
        "vertical_velocity_mm_yr": v_u,
        "east_west_std_mm_yr": std_e,
        "vertical_std_mm_yr": std_u,
        "valid_mask": valid,
    }


def compute_county_zonal_stats(
    counties_geojson: Path,
    transform: Affine,
    shape_hw: tuple[int, int],
    layers: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """Compute bilingual zonal deformation statistics across all counties in GeoJSON."""
    fc = json.loads(counties_geojson.read_text(encoding="utf-8"))
    rows, cols = shape_hw
    results: list[dict[str, Any]] = []

    for feat in fc["features"]:
        props = feat.get("properties", {})
        geom = [feat["geometry"]]
        mask = geometry_mask(geom, out_shape=(rows, cols), transform=transform, invert=True, all_touched=False)
        if not np.any(mask):
            mask = geometry_mask(geom, out_shape=(rows, cols), transform=transform, invert=True, all_touched=True)

        total_px = int(np.sum(mask))
        entry: dict[str, Any] = {
            "adm2_pcode": props.get("adm2_pcode", ""),
            "name_en": props.get("adm2_name", "Unknown"),
            "name_fa": props.get("adm2_name1", ""),
            "area_sqkm": float(props.get("area_sqkm", 0.0)),
            "total_pixels": total_px,
            "metrics": {},
        }
        for key, arr in layers.items():
            vals = arr[mask]
            fin = vals[np.isfinite(vals)]
            cov = float(fin.size / max(1, total_px) * 100.0)
            if fin.size == 0:
                entry["metrics"][key] = {"valid_pixels": 0, "valid_coverage_pct": 0.0}
                continue
            entry["metrics"][key] = {
                "valid_pixels": int(fin.size),
                "valid_coverage_pct": round(cov, 2),
                "median": round(float(np.median(fin)), 2),
                "mean": round(float(np.mean(fin)), 2),
                "p01": round(float(np.percentile(fin, 1)), 2),
                "p05": round(float(np.percentile(fin, 5)), 2),
                "p10": round(float(np.percentile(fin, 10)), 2),
                "p90": round(float(np.percentile(fin, 90)), 2),
                "min": round(float(np.min(fin)), 2),
                "max": round(float(np.max(fin)), 2),
            }
        results.append(entry)

    results.sort(key=lambda r: r["name_en"])
    return results


def _write_array_cog(
    arr: np.ndarray,
    tmp_tif: Path,
    dst_cog: Path,
    transform: Affine,
) -> Path:
    profile = {
        "driver": "GTiff",
        "height": arr.shape[0],
        "width": arr.shape[1],
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": transform,
        "nodata": np.nan,
        "compress": "deflate",
    }
    tmp_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(tmp_tif, "w", **profile) as dst:
        dst.write(arr.astype(np.float32), 1)
    _, ok = write_cog(tmp_tif, dst_cog)
    if not ok:
        raise RuntimeError(f"COG validation failed on {dst_cog}")
    return dst_cog


def run_province_recent_pipeline(
    settings: Settings,
    start_iso: str = "2026-04-01T00:00:00Z",
    end_iso: str = "2026-11-26T00:00:00Z",
    directions: tuple[str, ...] = ("DESCENDING", "ASCENDING"),
    max_epochs: int = 12,
    run_key: str = "province_2026",
    burst_filter: dict[str, list[tuple[int, str, int]]] | None = None,
    workers: int | None = None,
    cleanup_heavy: bool | None = None,
    prune_raw_zips: bool | None = None,
) -> Path:
    """Process province-wide IR028 bursts across Desc & Asc geometries, harmonize & decompose to 2D."""
    t_total = time.perf_counter()
    workers_eff = int(workers if workers is not None else settings.province.workers)
    cleanup_eff = bool(cleanup_heavy if cleanup_heavy is not None else settings.province.cleanup_heavy_intermediates)
    prune_eff = bool(prune_raw_zips if prune_raw_zips is not None else settings.province.prune_raw_zips_after_burst)

    run_id = f"prov_{run_key}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    interim_dir = settings.resolve_path(settings.paths.interim_dir) / "province" / run_key
    bursts_out_dir = interim_dir / "burst_grids"
    out_dir = settings.resolve_path(settings.paths.processed_dir) / "province" / run_key
    for d in (interim_dir, bursts_out_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    boundary_adapter = BoundaryAdapter(cache_dir=settings.resolve_path(settings.paths.cache_dir) / "boundaries")
    prov_geojson, counties_geojson, b_rec = boundary_adapter.ensure_tehran_boundaries(settings.aoi.province_pcode)
    grid = build_province_grid(prov_geojson, pixel_deg=settings.province.out_pixel_deg, pad_deg=0.01)

    roster = discover_province_bursts(settings, prov_geojson)
    dem_bounds = (grid.west - 0.15, grid.south - 0.15, grid.east + 0.15, grid.north + 0.15)
    dem_interp, _, _, h_med, _ = _extract_province_dem_interpolator(
        settings, dem_bounds, interim_dir / "province_dem_30m.tif"
    )

    manifest = RunManifest(
        run_id=run_id,
        phase="phase3_province",
        pipeline_version=f"{settings.project.pipeline_version}-province",
        software_versions={"engine": "native_tops_province_sbas"},
        parameters={
            "run_key": run_key,
            "grid_shape": [grid.rows, grid.cols],
            "pixel_deg": grid.pixel_deg,
            "looks": [settings.province.n_az_looks, settings.province.n_rg_looks],
            "wavelength_m": SENTINEL1_C_WAVELENGTH_M,
            "start_iso": start_iso,
            "end_iso": end_iso,
        },
        inputs=[b_rec],
    )

    try:
        mosaics: dict[str, dict[str, Any]] = {}
        layers_for_stats: dict[str, np.ndarray] = {}
        bounds_wgs84 = [grid.west, grid.south, grid.east, grid.north]

        for direction in directions:
            dir_meta = roster["directions"][direction]
            burst_list = dir_meta["bursts"]
            if burst_filter and direction in burst_filter:
                allowed = set(burst_filter[direction])
                burst_list = [
                    b for b in burst_list
                    if (int(b["relative_orbit"]), str(b["swath"]), int(b["burst_id"])) in allowed
                ]

            patches: list[dict[str, Any]] = []
            pending_indices = [
                i for i, bs in enumerate(burst_list)
                if not (bursts_out_dir / f"{direction[:3]}_{int(bs['relative_orbit']):03d}_{bs['swath']}_{int(bs['burst_id'])}.npz").exists()
            ]
            with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
                prefetched: dict[int, Any] = {}
                if pending_indices:
                    i0 = pending_indices[0]
                    bs0 = burst_list[i0]
                    prefetched[i0] = prefetch_pool.submit(
                        prepare_burst_inputs,
                        settings,
                        direction,
                        int(bs0["relative_orbit"]),
                        str(bs0["swath"]),
                        int(bs0["burst_id"]),
                        start_iso,
                        end_iso,
                        max_epochs,
                    )

                for idx, bspec in enumerate(burst_list):
                    rel_orb = int(bspec["relative_orbit"])
                    swath = str(bspec["swath"])
                    bid = int(bspec["burst_id"])
                    out_npz = bursts_out_dir / f"{direction[:3]}_{rel_orb:03d}_{swath}_{bid}.npz"
                    print(f"[{direction} {idx+1}/{len(burst_list)}] Burst {rel_orb}/{swath}/{bid}...", flush=True)

                    pre_inputs = prefetched.pop(idx).result() if idx in prefetched else None
                    # Start prefetching next uncached burst while CPU processes this one
                    for nxt in range(idx + 1, len(burst_list)):
                        nbs = burst_list[nxt]
                        nout = bursts_out_dir / f"{direction[:3]}_{int(nbs['relative_orbit']):03d}_{nbs['swath']}_{int(nbs['burst_id'])}.npz"
                        if not nout.exists() and nxt not in prefetched:
                            prefetched[nxt] = prefetch_pool.submit(
                                prepare_burst_inputs,
                                settings,
                                direction,
                                int(nbs["relative_orbit"]),
                                str(nbs["swath"]),
                                int(nbs["burst_id"]),
                                start_iso,
                                end_iso,
                                max_epochs,
                            )
                            break

                    run_burst_sbas_to_grid(
                        settings=settings,
                        orbit_direction=direction,
                        relative_orbit=rel_orb,
                        swath=swath,
                        burst_id=bid,
                        grid=grid,
                        dem_interp=dem_interp,
                        h_med=h_med,
                        start_iso=start_iso,
                        end_iso=end_iso,
                        out_npz=out_npz,
                        interim_root=interim_dir / "work",
                        max_epochs=max_epochs,
                        max_step=settings.province.max_step,
                        max_temporal_days=settings.province.max_temporal_days,
                        n_rg_looks=settings.province.n_rg_looks,
                        n_az_looks=settings.province.n_az_looks,
                        workers=workers_eff,
                        cleanup_heavy=cleanup_eff,
                        prune_raw_zips=prune_eff,
                        preloaded_inputs=pre_inputs,
                    )
                    with np.load(out_npz) as pd:
                        patch_dict = {k: pd[k] for k in pd.files}
                    qc_px = int(np.sum(np.isfinite(patch_dict["velocity_mm_yr"]) & (patch_dict["temporal_coherence"] >= 0.72)))
                    clos_val = float(patch_dict.get("closure_rms_rad", 0.0))
                    if qc_px < 400 or not np.isfinite(clos_val):
                        print(f"  [QC SKIP] {out_npz.name}: valid_tcoh_px={qc_px}, closure={clos_val}", flush=True)
                    else:
                        patches.append(patch_dict)

            if patches:
                mosaic = harmonize_burst_mosaic(
                    patches,
                    rows=grid.rows,
                    cols=grid.cols,
                    min_tie_coh=settings.province.min_tie_coherence,
                    province_mask=grid.province_mask,
                    anchor_stable_zero=True,
                )
                mosaics[direction] = mosaic
                dtag = "desc" if direction == "DESCENDING" else "asc"
                layers_for_stats[f"{dtag}_los_mm_yr"] = mosaic["velocity_mm_yr"]

                for arr_key, ptype, fname, unit in (
                    ("velocity_mm_yr", f"{dtag}_los_velocity", f"{dtag}_los_velocity_mm_yr.cog.tif", "mm/yr (LOS; negative=away/subsidence)"),
                    ("velocity_std_mm_yr", f"{dtag}_los_std", f"{dtag}_los_std_mm_yr.cog.tif", "mm/yr (1-sigma)"),
                    ("temporal_coherence", f"{dtag}_temporal_coherence", f"{dtag}_temporal_coherence.cog.tif", "dimensionless (0-1)"),
                ):
                    arr = mosaic[arr_key]
                    cog_dst = _write_array_cog(arr, interim_dir / f"{dtag}_{arr_key}.tif", out_dir / fname, grid.transform)
                    prov_px = max(1, int(np.sum(grid.province_mask)))
                    valid_frac = float(np.sum(np.isfinite(arr) & grid.province_mask) / prov_px)
                    manifest.outputs.append(
                        OutputProductRecord(
                            product_id=f"{run_id}_{dtag}_{arr_key}",
                            product_type=ptype,
                            path=str(cog_dst.relative_to(settings.project_root)),
                            unit=unit,
                            crs="EPSG:4326",
                            bounds_wgs84=bounds_wgs84,
                            valid_pixel_fraction=valid_frac,
                            date_start=start_iso,
                            date_end=end_iso,
                            sha256=sha256_file(cog_dst),
                            derived_from_ids=[b_rec.identifier],
                        )
                    )

        if "DESCENDING" in mosaics and "ASCENDING" in mosaics:
            decomp = decompose_los_to_2d(mosaics["DESCENDING"], mosaics["ASCENDING"])
            layers_for_stats["vertical_mm_yr"] = decomp["vertical_velocity_mm_yr"]
            layers_for_stats["east_west_mm_yr"] = decomp["east_west_velocity_mm_yr"]
            for arr_key, ptype, fname, unit in (
                ("vertical_velocity_mm_yr", "vertical_velocity", "vertical_velocity_mm_yr.cog.tif", "mm/yr (Up positive, subsidence negative)"),
                ("vertical_std_mm_yr", "vertical_std", "vertical_std_mm_yr.cog.tif", "mm/yr (1-sigma)"),
                ("east_west_velocity_mm_yr", "east_west_velocity", "east_west_velocity_mm_yr.cog.tif", "mm/yr (East positive, West negative)"),
                ("east_west_std_mm_yr", "east_west_std", "east_west_std_mm_yr.cog.tif", "mm/yr (1-sigma)"),
            ):
                arr = decomp[arr_key]
                cog_dst = _write_array_cog(arr, interim_dir / f"{arr_key}.tif", out_dir / fname, grid.transform)
                prov_px = max(1, int(np.sum(grid.province_mask)))
                valid_frac = float(np.sum(np.isfinite(arr) & grid.province_mask) / prov_px)
                manifest.outputs.append(
                    OutputProductRecord(
                        product_id=f"{run_id}_{arr_key}",
                        product_type=ptype,
                        path=str(cog_dst.relative_to(settings.project_root)),
                        unit=unit,
                        crs="EPSG:4326",
                        bounds_wgs84=bounds_wgs84,
                        valid_pixel_fraction=valid_frac,
                        date_start=start_iso,
                        date_end=end_iso,
                        sha256=sha256_file(cog_dst),
                        derived_from_ids=[b_rec.identifier],
                    )
                )

        county_stats = compute_county_zonal_stats(
            counties_geojson,
            transform=grid.transform,
            shape_hw=(grid.rows, grid.cols),
            layers=layers_for_stats,
        )
        (out_dir / "county_stats.json").write_text(
            json.dumps(county_stats, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        manifest.parameters["mosaic_summary"] = {
            d: {
                "tie_equations": m["tie_equations"],
                "offsets_mm_yr": m["patch_offsets_mm_yr"],
                "valid_province_pct": round(
                    float(np.sum(np.isfinite(m["velocity_mm_yr"]) & grid.province_mask) / max(1, int(np.sum(grid.province_mask))) * 100.0),
                    2,
                ),
            }
            for d, m in mosaics.items()
        }
        manifest.parameters["elapsed_sec"] = round(time.perf_counter() - t_total, 1)
        manifest.status = "completed"
        (out_dir / "province_summary.json").write_text(
            json.dumps(manifest.parameters, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except Exception as exc:
        manifest.status = "failed"
        manifest.errors.append(str(exc))
        raise
    finally:
        manifest.completed_at = utc_now_iso()
        manifest_path = settings.resolve_path(settings.paths.processed_dir) / "manifests" / f"{run_id}.json"
        save_manifest(manifest, manifest_path)

    return manifest_path


def run_historical_extension_pipeline(
    settings: Settings,
    corridor_bursts: list[tuple[str, int, str, int, str]] | None = None,
    start_year: int = 2015,
    end_year: int = 2026,
    epochs_per_corridor: int = 44,
    run_key: str = "historical_2015_2026",
    workers: int | None = None,
) -> Path:
    """Build multi-year (2015-2026) real-acquisition SBAS time series for representative Tehran corridors."""
    if corridor_bursts is None:
        corridor_bursts = [
            ("DESCENDING", 35, "IW2", 73894, "sw_tehran_islamshahr_baharestan"),
            ("DESCENDING", 35, "IW2", 73893, "tehran_urban_shahriar"),
            ("DESCENDING", 35, "IW2", 73895, "varamin_pakdasht_qarchak"),
            ("DESCENDING", 137, "IW3", 292981, "damavand_pardis_east"),
        ]

    workers_eff = int(workers if workers is not None else settings.province.workers)
    interim_dir = settings.resolve_path(settings.paths.interim_dir) / "historical" / run_key
    out_dir = settings.resolve_path(settings.paths.processed_dir) / "historical" / run_key
    for d in (interim_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    boundary_adapter = BoundaryAdapter(cache_dir=settings.resolve_path(settings.paths.cache_dir) / "boundaries")
    prov_geojson, _, _ = boundary_adapter.ensure_tehran_boundaries(settings.aoi.province_pcode)
    grid = build_province_grid(prov_geojson, pixel_deg=settings.province.out_pixel_deg, pad_deg=0.01)
    dem_bounds = (grid.west - 0.15, grid.south - 0.15, grid.east + 0.15, grid.north + 0.15)
    dem_interp, _, _, h_med, _ = _extract_province_dem_interpolator(
        settings, dem_bounds, interim_dir / "hist_dem_30m.tif"
    )

    summary: dict[str, Any] = {
        "run_key": run_key,
        "start_year": start_year,
        "end_year": end_year,
        "corridors": {},
    }

    for direction, rel_orb, swath, bid, label in corridor_bursts:
        out_npz = interim_dir / f"{label}.npz"
        run_burst_sbas_to_grid(
            settings=settings,
            orbit_direction=direction,
            relative_orbit=rel_orb,
            swath=swath,
            burst_id=bid,
            grid=grid,
            dem_interp=dem_interp,
            h_med=h_med,
            start_iso=f"{start_year}-01-01T00:00:00Z",
            end_iso=f"{end_year}-12-31T23:59:59Z",
            out_npz=out_npz,
            interim_root=interim_dir / "work",
            max_epochs=epochs_per_corridor,
            epoch_downsample_target=epochs_per_corridor,
            max_step=3,
            max_temporal_days=140.0,
            n_rg_looks=settings.province.n_rg_looks,
            n_az_looks=settings.province.n_az_looks,
            workers=workers_eff,
            cleanup_heavy=True,
            prune_raw_zips=True,
        )
        with np.load(out_npz) as pd:
            dates_iso = [str(x) for x in pd["dates_iso"].tolist()]
            dts = [_parse_iso(x) for x in dates_iso]
            gaps_days = [round((dts[i + 1] - dts[i]).total_seconds() / 86400.0, 1) for i in range(len(dts) - 1)]
            vel = pd["velocity_mm_yr"]
            ts = pd["timeseries_mm"]
            r0, r1, c0, c1 = int(pd["r0"]), int(pd["r1"]), int(pd["c0"]), int(pd["c1"])

            h5_path = out_dir / f"{label}_2015_2026.h5"
            with h5py.File(h5_path, "w") as hf:
                hf.create_dataset("dates_iso", data=np.array([d.encode("utf-8") for d in dates_iso]))
                hf.create_dataset("timeseries_mm", data=ts.astype(np.float32), compression="gzip", compression_opts=4)
                hf.create_dataset("velocity_mm_yr", data=vel.astype(np.float32), compression="gzip", compression_opts=4)
                hf.create_dataset("velocity_std_mm_yr", data=pd["velocity_std_mm_yr"].astype(np.float32), compression="gzip", compression_opts=4)
                hf.create_dataset("temporal_coherence", data=pd["temporal_coherence"].astype(np.float32), compression="gzip", compression_opts=4)
                hf.attrs["window_r0_r1_c0_c1"] = [r0, r1, c0, c1]
                hf.attrs["burst"] = f"{direction}_{rel_orb}_{swath}_{bid}"
                hf.attrs["ref_lon"] = float(pd["ref_lon"])
                hf.attrs["ref_lat"] = float(pd["ref_lat"])
                hf.attrs["unit"] = "mm (LOS; negative=away/subsidence)"

            fin_v = vel[np.isfinite(vel)]
            summary["corridors"][label] = {
                "burst": f"{direction}_{rel_orb}_{swath}_{bid}",
                "epochs_count": len(dates_iso),
                "date_start": dates_iso[0][:10],
                "date_end": dates_iso[-1][:10],
                "max_gap_days": max(gaps_days) if gaps_days else 0.0,
                "closure_rms_rad": round(float(pd["closure_rms_rad"]), 4),
                "vel_p05_mm_yr": round(float(np.percentile(fin_v, 5)), 2) if fin_v.size else None,
                "vel_min_mm_yr": round(float(np.min(fin_v)), 2) if fin_v.size else None,
                "h5_path": str(h5_path.relative_to(settings.project_root)),
            }

    summary_path = out_dir / "historical_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary_path
