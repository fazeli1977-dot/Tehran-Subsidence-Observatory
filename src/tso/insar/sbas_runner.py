from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import map_coordinates, uniform_filter

from tso.adapters.boundaries import BoundaryAdapter
from tso.adapters.cdse import BurstItem, CDSEAdapter
from tso.adapters.dem import CopernicusDemAdapter
from tso.config import Settings
from tso.insar.native_tops import (
    SPEED_OF_LIGHT_MPS,
    _block_mean,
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
    extract_geom_bounds,
    mosaic_dem_for_bounds,
)
from tso.insar.sbas import (
    build_sbas_network,
    compute_closure_stats,
    invert_sbas_wls,
    remove_stack_ramp_and_topo_common,
    save_sbas_hdf5,
    select_reference_point,
)
from tso.insar.snap import SENTINEL1_C_WAVELENGTH_M, find_snaphu_exe
from tso.metadata.provenance import (
    InputSourceRecord,
    OutputProductRecord,
    RunManifest,
    save_manifest,
    sha256_file,
    utc_now_iso,
)
from tso.products.cog import write_cog
from tso.qc.metrics import phase_to_los_mm


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def audit_sbas_epochs(
    settings: Settings,
    start_iso: str = "2026-06-20T00:00:00Z",
    end_iso: str = "2026-11-25T00:00:00Z",
    platform_filter: str | None = "S1D",
) -> list[dict[str, Any]]:
    cdse = CDSEAdapter(odata_base=settings.sources.cdse.odata_base, token_url=settings.sources.cdse.token_url)
    bursts = cdse.search_bursts(
        burst_id=settings.pilot.burst_id,
        swath=settings.pilot.swath_identifier,
        orbit_direction=settings.pilot.orbit_direction,
        relative_orbit=settings.pilot.relative_orbit,
        polarization=settings.pilot.polarization,
        start_iso=start_iso,
        end_iso=end_iso,
    )
    bursts.sort(key=lambda b: b.start_time)
    if platform_filter:
        bursts = [b for b in bursts if b.platform == platform_filter]

    out: list[dict[str, Any]] = []
    for b in bursts:
        orb = cdse.find_orbit_file(b.platform, b.start_time, orbit_type="AUX_POEORB")
        out.append({
            "date": b.start_time[:10],
            "start_time": b.start_time,
            "platform": b.platform,
            "name": b.name,
            "has_poeorb": orb is not None,
            "poeorb_name": orb["Name"] if orb else None,
        })
    return out


def run_pilot_sbas_pipeline(
    settings: Settings,
    start_iso: str = "2026-06-20T00:00:00Z",
    end_iso: str = "2026-11-25T00:00:00Z",
    platform_filter: str = "S1D",
    max_epochs: int = 11,
    max_step: int = 2,
    max_temporal_days: float = 36.0,
    n_rg_looks: int = 12,
    n_az_looks: int = 3,
    out_pixel_deg: float = 0.0005,
    run_key: str = "pilot_s1d_2026",
) -> Path:
    """Resumable multi-epoch SBAS pipeline on a single-burst stack."""
    t_total = time.perf_counter()
    snaphu_exe = find_snaphu_exe(settings.project_root)
    if snaphu_exe is None:
        raise FileNotFoundError("snaphu.exe not found")
    if not settings.credentials.cdse_username or not settings.credentials.cdse_password:
        raise ValueError("CDSE credentials missing in .env")

    run_id = f"sbas_{run_key}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    interim_dir = settings.resolve_path(settings.paths.interim_dir) / "sbas" / run_key
    coreg_dir = interim_dir / "coreg"
    pairs_dir = interim_dir / "pairs"
    out_dir = settings.resolve_path(settings.paths.processed_dir) / "sbas" / run_key
    logs_dir = settings.resolve_path(settings.paths.logs_dir) / run_key
    for d in (interim_dir, coreg_dir, pairs_dir, out_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    manifest = RunManifest(
        run_id=run_id,
        phase="phase2_sbas",
        pipeline_version=f"{settings.project.pipeline_version}-sbas",
        software_versions={"engine": "native_tops_sbas", "snaphu": str(snaphu_exe)},
        parameters={
            "run_key": run_key,
            "burst_id": settings.pilot.burst_id,
            "swath": settings.pilot.swath_identifier,
            "relative_orbit": settings.pilot.relative_orbit,
            "platform_filter": platform_filter,
            "max_step": max_step,
            "max_temporal_days": max_temporal_days,
            "looks": [n_az_looks, n_rg_looks],
            "out_pixel_deg": out_pixel_deg,
            "wavelength_m": SENTINEL1_C_WAVELENGTH_M,
        },
    )

    try:
        boundary_adapter = BoundaryAdapter(cache_dir=settings.resolve_path(settings.paths.cache_dir) / "boundaries")
        _, _, b_rec = boundary_adapter.ensure_tehran_boundaries(province_pcode=settings.aoi.province_pcode)
        manifest.inputs.append(b_rec)

        cdse = CDSEAdapter(odata_base=settings.sources.cdse.odata_base, token_url=settings.sources.cdse.token_url)
        bursts = cdse.search_bursts(
            burst_id=settings.pilot.burst_id,
            swath=settings.pilot.swath_identifier,
            orbit_direction=settings.pilot.orbit_direction,
            relative_orbit=settings.pilot.relative_orbit,
            polarization=settings.pilot.polarization,
            start_iso=start_iso,
            end_iso=end_iso,
        )
        bursts = [b for b in sorted(bursts, key=lambda x: x.start_time) if b.platform == platform_filter]

        # Keep only epochs that have AUX_POEORB available (strict precision orbit guarantee)
        eligible: list[BurstItem] = []
        for b in bursts:
            if cdse.find_orbit_file(b.platform, b.start_time, orbit_type="AUX_POEORB") is not None:
                eligible.append(b)
        if len(eligible) > max_epochs:
            eligible = eligible[-max_epochs:]
        if len(eligible) < 4:
            raise RuntimeError(f"Too few epochs with AUX_POEORB ({len(eligible)}) for SBAS")

        print(f"[SBAS 1/5] Selected {len(eligible)} {platform_filter} epochs with AUX_POEORB ({eligible[0].start_time[:10]} -> {eligible[-1].start_time[:10]})", flush=True)

        # Download bursts & orbits (cache-aware)
        raw_bursts_dir = settings.resolve_path(settings.paths.raw_dir) / "sentinel1" / "pilot"
        orb_dir = settings.resolve_path(settings.paths.raw_dir) / "orbits"
        token = cdse.fetch_access_token(settings.credentials.cdse_username, settings.credentials.cdse_password)

        burst_zips: list[Path] = []
        orbit_eofs: list[Path] = []
        for idx, b in enumerate(eligible):
            print(f"  [{idx+1}/{len(eligible)}] Ensuring {b.name} & AUX_POEORB...", flush=True)
            rec = cdse.download_burst_zip(
                b, raw_bursts_dir, settings.credentials.cdse_username, settings.credentials.cdse_password
            )
            eof_path, eof_name = _ensure_poeorb_file(cdse, b, orb_dir, token)
            burst_zips.append(Path(rec.local_path or ""))
            orbit_eofs.append(eof_path)
            manifest.inputs.append(rec)
            manifest.inputs.append(
                InputSourceRecord(
                    source_name="CDSE AUX_POEORB",
                    url=settings.sources.cdse.odata_base,
                    identifier=eof_name,
                    acquisition_date=b.start_time,
                    license=settings.sources.cdse.license,
                    sha256=sha256_file(eof_path),
                    local_path=str(eof_path),
                )
            )

        bounds = extract_geom_bounds(eligible[0].geo_footprint, pad_deg=0.05)
        dem_adapter = CopernicusDemAdapter(
            cache_dir=settings.resolve_path(settings.paths.cache_dir) / "dem",
            cog_s3_base=settings.sources.copernicus_dem.cog_s3_base,
        )
        dem_recs = dem_adapter.ensure_tiles_for_bbox(bounds)
        manifest.inputs.extend(dem_recs)
        dem_mosaic = mosaic_dem_for_bounds(
            [Path(r.local_path) for r in dem_recs if r.local_path],
            bounds=bounds,
            out_tif=interim_dir / "sbas_dem_30m.tif",
        )

        # Common Master geometry (middle epoch minimizes temporal/perpendicular baseline)
        master_idx = len(eligible) // 2
        meta0 = load_burst_meta(burst_zips[master_idx])
        orb0 = load_orbit_eof(orbit_eofs[master_idx], meta0.burst_start_utc)

        with rasterio.open(dem_mosaic) as dem_src:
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

        print(f"[SBAS 2/5] Computing common master radar geometry ({eligible[master_idx].start_time[:10]}) & coregistering stack...", flush=True)
        c_lines = np.linspace(0, meta0.lines - 1, 96)
        c_samps = np.linspace(0, meta0.samples - 1, 160)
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

        # Resample each epoch ONCE onto common master grid (resumable cache in coreg_dir)
        coreg_files: list[Path] = []
        for idx, b in enumerate(eligible):
            date_tag = b.start_time[:10].replace("-", "")
            cpath = coreg_dir / f"coreg_{date_tag}.npz"
            coreg_files.append(cpath)
            if cpath.exists():
                print(f"  [coreg {idx+1}/{len(eligible)}] Cached {cpath.name}", flush=True)
                continue

            print(f"  [coreg {idx+1}/{len(eligible)}] Coregistering {date_tag}...", flush=True)
            if idx == master_idx:
                slc_m = np.where(valid_master, read_burst_slc(meta0), 0.0 + 0.0j).astype(np.complex64)
                dr0 = np.zeros((meta0.lines, meta0.samples), dtype=np.float32)
                np.savez(cpath, slc=slc_m, dr_m=dr0, valid=valid_master)
                continue

            mk = load_burst_meta(burst_zips[idx])
            ok = load_orbit_eof(orbit_eofs[idx], mk.burst_start_utc)
            tk_c, rk_c = solve_zero_doppler_ecef(ecefs_c, ok, t_init_s=0.5 * mk.lines * mk.azimuth_time_interval_s)
            lk_c = tk_c / mk.azimuth_time_interval_s
            sk_c = ((2.0 * rk_c / SPEED_OF_LIGHT_MPS) - mk.slant_range_time_s) * mk.range_sampling_rate_hz
            dr_c = r0_c - rk_c  # relative range delta (master - k)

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

        # Build SBAS pair network
        acq_dts = [_parse_iso(b.start_time) for b in eligible]
        pairs, triangles = build_sbas_network(acq_dts, max_step=max_step, max_temporal_days=max_temporal_days)
        print(f"[SBAS 3/5] Processing {len(pairs)} interferograms ({len(triangles)} closure triangles)...", flush=True)

        pair_files: list[Path] = []
        for p_idx, spec in enumerate(pairs):
            pfile = pairs_dir / f"pair_{spec.date1}_{spec.date2}.npz"
            pair_files.append(pfile)
            if pfile.exists():
                print(f"  [pair {p_idx+1}/{len(pairs)}] Cached {pfile.name}", flush=True)
                continue

            d1 = np.load(coreg_files[spec.idx1])
            d2 = np.load(coreg_files[spec.idx2])
            v12 = d1["valid"] & d2["valid"]
            c1 = d1["slc"]
            c2 = d2["slc"]
            # dr(i, j) = r_i - r_j = (r0 - r_j) - (r0 - r_i) = d2["dr_m"] - d1["dr_m"]
            dr_12 = d2["dr_m"].astype(np.float64) - d1["dr_m"].astype(np.float64)
            geom_ph = (4.0 * np.pi / meta0.wavelength_m) * dr_12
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
            pair_work = pairs_dir / f"snaphu_{spec.date1}_{spec.date2}"
            unw_rad = run_snaphu_unwrap(
                ifg_filt,
                coh_ml,
                snaphu_exe=snaphu_exe,
                work_dir=pair_work,
                log_file=logs_dir / f"snaphu_{spec.date1}_{spec.date2}.log",
                n_rg_looks=n_rg_looks,
                n_az_looks=n_az_looks,
            )
            unw_rad = np.where(v_ml, unw_rad, np.nan).astype(np.float32)
            mcoh = float(np.nanmean(coh_ml))
            print(f"  [pair {p_idx+1}/{len(pairs)}] {spec.date1}->{spec.date2} ({spec.dt_days:.0f}d) done | mean_coh={mcoh:.3f}", flush=True)
            np.savez(pfile, unw_rad=unw_rad, coh=coh_ml.astype(np.float32))

        print("[SBAS 4/5] Geocoding stack, removing orbital/topo ramp, referencing & inverting...", flush=True)
        west = max(float(np.nanmin(lon_c)), float(dem_bounds.left))
        east = min(float(np.nanmax(lon_c)), float(dem_bounds.right))
        south = max(float(np.nanmin(lat_c)), float(dem_bounds.bottom))
        north = min(float(np.nanmax(lat_c)), float(dem_bounds.top))

        out_cols = max(16, int(np.ceil((east - west) / out_pixel_deg)))
        out_rows = max(16, int(np.ceil((north - south) / out_pixel_deg)))
        out_lon = west + (np.arange(out_cols, dtype=np.float64) + 0.5) * out_pixel_deg
        out_lat = north - (np.arange(out_rows, dtype=np.float64) + 0.5) * out_pixel_deg
        gx, gy = np.meshgrid(out_lon, out_lat)

        h_geo = dem_interp(np.column_stack([gy.ravel(), gx.ravel()])).reshape(gx.shape)
        valid_dem_geo = np.isfinite(h_geo)
        ecefs_geo = lonlat_height_to_ecef(gx, gy, np.where(valid_dem_geo, h_geo, h_med))
        t_geo, r_geo = solve_zero_doppler_ecef(ecefs_geo, orb0, t_init_s=0.5 * meta0.lines * meta0.azimuth_time_interval_s)

        ml_y = ((t_geo / meta0.azimuth_time_interval_s) - 0.5 * (n_az_looks - 1)) / float(n_az_looks)
        ml_x = ((((2.0 * r_geo / SPEED_OF_LIGHT_MPS) - meta0.slant_range_time_s) * meta0.range_sampling_rate_hz) - 0.5 * (n_rg_looks - 1)) / float(n_rg_looks)
        ml_coords = np.array([ml_y, ml_x], dtype=np.float32)

        dy_m = out_pixel_deg * 111320.0
        dx_m = out_pixel_deg * 111320.0 * np.cos(np.deg2rad(np.nanmean(out_lat)))
        dh_dy, dh_dx = np.gradient(np.where(valid_dem_geo, h_geo, h_med), dy_m, dx_m)
        slope_deg = np.rad2deg(np.arctan(np.hypot(dh_dx, dh_dy)))

        m_pairs = len(pair_files)
        raw_disp_stack = np.full((m_pairs, out_rows, out_cols), np.nan, dtype=np.float32)
        coh_stack = np.full((m_pairs, out_rows, out_cols), np.nan, dtype=np.float32)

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

            mask_g = in_ml & v_g & np.isfinite(u_g) & np.isfinite(c_g) & (slope_deg <= 35.0)
            u_g = np.where(mask_g, u_g, np.nan)
            c_g = np.where(mask_g, c_g, np.nan)

            # Geophysical LOS convention: negative = ground moving away from satellite (subsidence)
            raw_disp_stack[p_idx] = phase_to_los_mm(u_g, wavelength_m=meta0.wavelength_m, sign=-1)
            coh_stack[p_idx] = c_g

        disp_stack, bg_count = remove_stack_ramp_and_topo_common(
            raw_disp_stack,
            coh_stack,
            pairs=pairs,
            acq_datetimes=acq_dts,
            elevation_m=h_geo,
            slope_deg=slope_deg,
            min_coh=0.50,
        )
        phase_stack = disp_stack * np.float32(-4.0 * np.pi / (meta0.wavelength_m * 1000.0))
        manifest.parameters["detrend_background_pixels"] = bg_count

        ref_info = select_reference_point(
            disp_stack, coh_stack, lon_grid=gx, lat_grid=gy, slope_deg=slope_deg, min_mean_coh=0.65, max_slope_deg=10.0
        )
        disp_ref = disp_stack - disp_stack[:, ref_info.row : ref_info.row + 1, ref_info.col : ref_info.col + 1]
        phase_ref = phase_stack - phase_stack[:, ref_info.row : ref_info.row + 1, ref_info.col : ref_info.col + 1]

        closure_stats = compute_closure_stats(phase_ref, triangles, min_abs_coh_mask=np.all(coh_stack >= 0.35, axis=0))
        inv = invert_sbas_wls(
            disp_ref,
            coh_stack,
            pairs,
            acq_dts,
            min_pair_coh=settings.qc_thresholds.min_pair_coherence_unw,
        )

        print(f"[SBAS 5/5] Writing HDF5 & COG products (closure_rms={closure_stats.rms_closure_rad})...", flush=True)
        transform = from_origin(west, north, out_pixel_deg, out_pixel_deg)
        bounds_wgs84 = [west, south, east, north]
        h5_path = save_sbas_hdf5(
            out_dir / "timeseries.h5",
            [b.start_time for b in eligible],
            inv["timeseries_mm"],
            inv["velocity_mm_yr"],
            inv["velocity_std_mm_yr"],
            inv["temporal_coherence"],
            bounds_wgs84,
            ref_info,
        )

        profile = {
            "driver": "GTiff",
            "height": out_rows,
            "width": out_cols,
            "count": 1,
            "dtype": "float32",
            "crs": "EPSG:4326",
            "transform": transform,
            "nodata": np.nan,
            "compress": "deflate",
        }
        cog_products: list[tuple[str, str, Path, str]] = [
            ("velocity_los_mm_yr", "los_velocity_sbas", out_dir / "velocity_los_mm_yr.cog.tif", "mm/yr (LOS; negative=away/subsidence)"),
            ("velocity_std_mm_yr", "los_velocity_uncertainty", out_dir / "velocity_std_mm_yr.cog.tif", "mm/yr (1-sigma)"),
            ("temporal_coherence", "temporal_coherence", out_dir / "temporal_coherence.cog.tif", "dimensionless (0-1)"),
        ]
        arrays = [inv["velocity_mm_yr"], inv["velocity_std_mm_yr"], inv["temporal_coherence"]]

        vel_fin = inv["velocity_mm_yr"][np.isfinite(inv["velocity_mm_yr"])]
        valid_frac = float(vel_fin.size / max(1, inv["velocity_mm_yr"].size))
        input_ids = [r.identifier for r in manifest.inputs]

        for (name_key, ptype, cog_dst, unit), arr in zip(cog_products, arrays):
            raw_tif = interim_dir / f"{name_key}.tif"
            with rasterio.open(raw_tif, "w", **profile) as dst:
                dst.write(arr.astype(np.float32), 1)
            _, ok = write_cog(raw_tif, cog_dst)
            if not ok:
                raise RuntimeError(f"COG validation failed on {cog_dst}")
            manifest.outputs.append(
                OutputProductRecord(
                    product_id=f"{run_id}_{name_key}",
                    product_type=ptype,
                    path=str(cog_dst.relative_to(settings.project_root)),
                    unit=unit,
                    crs="EPSG:4326",
                    bounds_wgs84=bounds_wgs84,
                    valid_pixel_fraction=valid_frac,
                    date_start=eligible[0].start_time,
                    date_end=eligible[-1].start_time,
                    sha256=sha256_file(cog_dst),
                    derived_from_ids=input_ids,
                )
            )

        manifest.outputs.append(
            OutputProductRecord(
                product_id=f"{run_id}_timeseries_h5",
                product_type="sbas_timeseries_hdf5",
                path=str(h5_path.relative_to(settings.project_root)),
                unit="mm (LOS; negative=away/subsidence)",
                crs="EPSG:4326",
                bounds_wgs84=bounds_wgs84,
                valid_pixel_fraction=valid_frac,
                date_start=eligible[0].start_time,
                date_end=eligible[-1].start_time,
                sha256=sha256_file(h5_path),
                derived_from_ids=input_ids,
            )
        )

        manifest.parameters["reference_point"] = {
            "row": ref_info.row,
            "col": ref_info.col,
            "lon": ref_info.lon,
            "lat": ref_info.lat,
            "mean_coherence": ref_info.mean_coherence,
            "temporal_std_mm": ref_info.temporal_std_mm,
            "rationale": ref_info.rationale,
        }
        manifest.parameters["closure_stats"] = {
            "triangle_count": closure_stats.triangle_count,
            "rms_closure_rad": closure_stats.rms_closure_rad,
            "median_abs_closure_rad": closure_stats.median_abs_closure_rad,
            "fraction_within_half_cycle": closure_stats.fraction_within_half_cycle,
        }
        manifest.parameters["sbas_summary"] = {
            "epochs": [b.start_time[:10] for b in eligible],
            "pairs_count": len(pairs),
            "valid_pixels": int(vel_fin.size),
            "total_pixels": int(inv["velocity_mm_yr"].size),
            "valid_fraction": valid_frac,
            "elapsed_sec": round(time.perf_counter() - t_total, 1),
        }
        manifest.status = "completed"
        (out_dir / "sbas_summary.json").write_text(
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
