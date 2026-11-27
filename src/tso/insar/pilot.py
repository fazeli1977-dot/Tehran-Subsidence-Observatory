from __future__ import annotations

import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.merge import merge

from tso.adapters.boundaries import BoundaryAdapter
from tso.adapters.cdse import BurstItem, CDSEAdapter
from tso.adapters.dem import CopernicusDemAdapter
from tso.config import Settings
from tso.insar.snap import (
    SENTINEL1_C_WAVELENGTH_M,
    IfgGraphParams,
    build_ifg_export_graph_xml,
    build_import_geocode_graph_xml,
    find_snap_gpt,
    find_snaphu_exe,
    parse_snaphu_conf,
)
from tso.metadata.provenance import (
    OutputProductRecord,
    RunManifest,
    save_manifest,
    sha256_file,
    utc_now_iso,
)
from tso.products.cog import write_cog
from tso.qc.metrics import build_quality_mask, phase_to_los_mm


def _parse_iso_dt(value: str) -> datetime:
    cleaned = value.replace("Z", "+00:00")
    dt = datetime.fromisoformat(cleaned)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def extract_geom_bounds(geo_footprint: dict[str, Any], pad_deg: float = 0.05) -> tuple[float, float, float, float]:
    xs: list[float] = []
    ys: list[float] = []

    def _walk(coords: Any) -> None:
        if isinstance(coords, (list, tuple)) and coords:
            if isinstance(coords[0], (int, float)) and len(coords) >= 2:
                xs.append(float(coords[0]))
                ys.append(float(coords[1]))
            else:
                for item in coords:
                    _walk(item)

    _walk(geo_footprint.get("coordinates", []))
    if not xs or not ys:
        raise ValueError("Empty geo_footprint coordinates")
    return (min(xs) - pad_deg, min(ys) - pad_deg, max(xs) + pad_deg, max(ys) + pad_deg)


def select_pilot_pair(
    bursts: list[BurstItem],
    max_temporal_baseline_days: int = 48,
    min_temporal_baseline_days: int = 6,
    now_utc: datetime | None = None,
    prefer_poeorb_lag_days: int = 21,
) -> tuple[BurstItem, BurstItem]:
    if len(bursts) < 2:
        raise ValueError("Need at least 2 bursts to form an interferometric pair")

    ordered = sorted(bursts, key=lambda b: _parse_iso_dt(b.start_time))
    ref_now = now_utc or datetime.now(UTC)

    candidates: list[tuple[bool, datetime, BurstItem, BurstItem, float]] = []
    for i in range(len(ordered) - 1):
        b1 = ordered[i]
        t1 = _parse_iso_dt(b1.start_time)
        for j in range(i + 1, len(ordered)):
            b2 = ordered[j]
            t2 = _parse_iso_dt(b2.start_time)
            dt_days = (t2 - t1).total_seconds() / 86400.0
            if dt_days < min_temporal_baseline_days or dt_days > max_temporal_baseline_days:
                continue
            age_days = (ref_now - t2).total_seconds() / 86400.0
            poeorb_ready = age_days >= prefer_poeorb_lag_days
            candidates.append((poeorb_ready, t2, b1, b2, dt_days))

    if not candidates:
        raise ValueError(
            f"No burst pair found within [{min_temporal_baseline_days}, {max_temporal_baseline_days}] days"
        )

    candidates.sort(key=lambda item: (item[0], item[1], -item[4]), reverse=True)
    _, _, ref_burst, sec_burst, _ = candidates[0]
    return ref_burst, sec_burst


def mosaic_dem_for_bounds(
    tile_paths: list[Path],
    bounds: tuple[float, float, float, float],
    out_tif: Path,
    nodata: float = -32768.0,
) -> Path:
    if not tile_paths:
        raise ValueError("tile_paths must not be empty")
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    datasets = [rasterio.open(p) for p in tile_paths]
    try:
        mosaic, out_transform = merge(datasets, bounds=bounds, nodata=nodata)
        profile = datasets[0].profile.copy()
        profile.update(
            driver="GTiff",
            height=mosaic.shape[1],
            width=mosaic.shape[2],
            transform=out_transform,
            nodata=nodata,
            dtype="float32",
            compress="deflate",
        )
        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(mosaic.astype(np.float32))
    finally:
        for ds in datasets:
            ds.close()
    return out_tif


def run_command_logged(cmd: list[str], cwd: Path, log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, check=False)
    combined = (
        f"CMD: {' '.join(cmd)}\n"
        f"CWD: {cwd}\n"
        f"RETURNCODE: {proc.returncode}\n"
        f"--- STDOUT ---\n{proc.stdout}\n"
        f"--- STDERR ---\n{proc.stderr}\n"
    )
    log_file.write_text(combined, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}). See log: {log_file}")


def discover_pilot_pair_metadata(
    settings: Settings,
    start_iso: str = "2026-08-01T00:00:00Z",
    end_iso: str | None = None,
) -> dict[str, Any]:
    resolved_end = end_iso or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    boundary_adapter = BoundaryAdapter(cache_dir=settings.resolve_path(settings.paths.cache_dir) / "boundaries")
    adm1_path, adm2_path, boundary_rec = boundary_adapter.ensure_tehran_boundaries(
        province_pcode=settings.aoi.province_pcode
    )

    cdse = CDSEAdapter(
        odata_base=settings.sources.cdse.odata_base,
        token_url=settings.sources.cdse.token_url,
    )
    bursts = cdse.search_bursts(
        burst_id=settings.pilot.burst_id,
        swath=settings.pilot.swath_identifier,
        orbit_direction=settings.pilot.orbit_direction,
        relative_orbit=settings.pilot.relative_orbit,
        polarization=settings.pilot.polarization,
        start_iso=start_iso,
        end_iso=resolved_end,
    )
    ref_b, sec_b = select_pilot_pair(
        bursts,
        max_temporal_baseline_days=settings.pilot.max_temporal_baseline_days,
    )
    poeorb_ref = cdse.find_orbit_file(ref_b.platform, ref_b.start_time, orbit_type="AUX_POEORB")
    poeorb_sec = cdse.find_orbit_file(sec_b.platform, sec_b.start_time, orbit_type="AUX_POEORB")
    dt_days = (_parse_iso_dt(sec_b.start_time) - _parse_iso_dt(ref_b.start_time)).total_seconds() / 86400.0

    return {
        "adm1_path": str(adm1_path),
        "adm2_path": str(adm2_path),
        "boundary_source": boundary_rec.source_name,
        "bursts_found": len(bursts),
        "ref_burst": {"id": ref_b.id, "name": ref_b.name, "platform": ref_b.platform, "start": ref_b.start_time},
        "sec_burst": {"id": sec_b.id, "name": sec_b.name, "platform": sec_b.platform, "start": sec_b.start_time},
        "temporal_baseline_days": round(dt_days, 2),
        "poeorb_ref": poeorb_ref["Name"] if poeorb_ref else None,
        "poeorb_sec": poeorb_sec["Name"] if poeorb_sec else None,
    }


def run_pilot_pair_end_to_end(
    settings: Settings,
    start_iso: str = "2026-08-01T00:00:00Z",
    end_iso: str | None = None,
) -> Path:
    gpt_exe = find_snap_gpt()
    if gpt_exe is None:
        raise FileNotFoundError("ESA SNAP gpt.exe not found. Install SNAP 14 or set SNAP_GPT_PATH.")
    snaphu_exe = find_snaphu_exe(settings.project_root)
    if snaphu_exe is None:
        raise FileNotFoundError("snaphu.exe not found. Install Windows SNAPHU or set SNAPHU_EXE_PATH.")
    if not settings.credentials.cdse_username or not settings.credentials.cdse_password:
        raise ValueError("CDSE credentials missing in .env (CDSE_USERNAME / CDSE_PASSWORD).")

    resolved_end = end_iso or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = f"pilot_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    manifest = RunManifest(
        run_id=run_id,
        phase="phase1_pilot",
        pipeline_version=settings.project.pipeline_version,
        software_versions={"gpt": str(gpt_exe), "snaphu": str(snaphu_exe)},
        parameters={
            "burst_id": settings.pilot.burst_id,
            "swath": settings.pilot.swath_identifier,
            "relative_orbit": settings.pilot.relative_orbit,
            "orbit_direction": settings.pilot.orbit_direction,
            "wavelength_m": SENTINEL1_C_WAVELENGTH_M,
        },
    )

    try:
        boundary_adapter = BoundaryAdapter(cache_dir=settings.resolve_path(settings.paths.cache_dir) / "boundaries")
        _, _, boundary_rec = boundary_adapter.ensure_tehran_boundaries(province_pcode=settings.aoi.province_pcode)
        manifest.inputs.append(boundary_rec)

        cdse = CDSEAdapter(
            odata_base=settings.sources.cdse.odata_base,
            token_url=settings.sources.cdse.token_url,
        )
        bursts = cdse.search_bursts(
            burst_id=settings.pilot.burst_id,
            swath=settings.pilot.swath_identifier,
            orbit_direction=settings.pilot.orbit_direction,
            relative_orbit=settings.pilot.relative_orbit,
            polarization=settings.pilot.polarization,
            start_iso=start_iso,
            end_iso=resolved_end,
        )
        ref_b, sec_b = select_pilot_pair(bursts, max_temporal_baseline_days=settings.pilot.max_temporal_baseline_days)

        raw_bursts_dir = settings.resolve_path(settings.paths.raw_dir) / "sentinel1" / "pilot"
        ref_rec = cdse.download_burst_zip(
            ref_b,
            raw_bursts_dir,
            settings.credentials.cdse_username,
            settings.credentials.cdse_password,
        )
        sec_rec = cdse.download_burst_zip(
            sec_b,
            raw_bursts_dir,
            settings.credentials.cdse_username,
            settings.credentials.cdse_password,
        )
        manifest.inputs.extend([ref_rec, sec_rec])

        bounds = extract_geom_bounds(ref_b.geo_footprint, pad_deg=0.05)
        dem_adapter = CopernicusDemAdapter(
            cache_dir=settings.resolve_path(settings.paths.cache_dir) / "dem",
            cog_s3_base=settings.sources.copernicus_dem.cog_s3_base,
        )
        dem_recs = dem_adapter.ensure_tiles_for_bbox(bounds)
        manifest.inputs.extend(dem_recs)

        interim_dir = settings.resolve_path(settings.paths.interim_dir) / "pilot" / run_id
        interim_dir.mkdir(parents=True, exist_ok=True)
        logs_dir = settings.resolve_path(settings.paths.logs_dir) / run_id

        dem_mosaic = mosaic_dem_for_bounds(
            [Path(r.local_path) for r in dem_recs if r.local_path],
            bounds=bounds,
            out_tif=interim_dir / "pilot_dem_30m.tif",
        )

        ref_zip = Path(ref_rec.local_path or "")
        sec_zip = Path(sec_rec.local_path or "")
        filtered_dim = interim_dir / "filtered_ifg.dim"
        snaphu_dir = interim_dir / "snaphu_export"
        snaphu_dir.mkdir(parents=True, exist_ok=True)

        ifg_xml = build_ifg_export_graph_xml(
            ref_product=ref_zip,
            sec_product=sec_zip,
            filtered_dim_out=filtered_dim,
            snaphu_export_dir=snaphu_dir,
            params=IfgGraphParams(
                subswath=settings.pilot.swath_identifier,
                polarisation=settings.pilot.polarization,
                single_burst=True,
                external_dem_path=dem_mosaic,
            ),
        )
        ifg_graph_path = interim_dir / "graph_ifg_export.xml"
        ifg_graph_path.write_text(ifg_xml, encoding="utf-8")
        run_command_logged([str(gpt_exe), str(ifg_graph_path)], cwd=interim_dir, log_file=logs_dir / "gpt_ifg.log")

        conf_files = list(snaphu_dir.rglob("snaphu.conf"))
        if not conf_files:
            raise FileNotFoundError(f"snaphu.conf not generated inside {snaphu_dir}")
        conf_path = conf_files[0]
        snaphu_args = parse_snaphu_conf(conf_path)
        run_command_logged([str(snaphu_exe), *snaphu_args], cwd=conf_path.parent, log_file=logs_dir / "snaphu.log")

        unw_hdrs = sorted(conf_path.parent.glob("UnwPhase_*.hdr"))
        if not unw_hdrs:
            raise FileNotFoundError(f"UnwPhase_*.hdr not generated inside {conf_path.parent}")

        geocoded_tif = interim_dir / "pilot_geocoded.tif"
        imp_xml = build_import_geocode_graph_xml(
            filtered_dim=filtered_dim,
            unwrapped_hdr=unw_hdrs[0],
            output_tif=geocoded_tif,
            external_dem_path=dem_mosaic,
        )
        imp_graph_path = interim_dir / "graph_import_geocode.xml"
        imp_graph_path.write_text(imp_xml, encoding="utf-8")
        run_command_logged(
            [str(gpt_exe), str(imp_graph_path)], cwd=interim_dir, log_file=logs_dir / "gpt_geocode.log"
        )

        out_dir = settings.resolve_path(settings.paths.processed_dir) / "pilot" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        with rasterio.open(geocoded_tif) as src:
            descs = [d or "" for d in src.descriptions]
            unw_idx = next((i + 1 for i, d in enumerate(descs) if d.startswith("Unw_Phase")), None)
            coh_idx = next((i + 1 for i, d in enumerate(descs) if d.startswith("coh_")), None)
            ls_idx = next((i + 1 for i, d in enumerate(descs) if "layover" in d.lower()), None)
            if unw_idx is None or coh_idx is None:
                raise RuntimeError(f"Expected Unw_Phase and coh_ bands in {geocoded_tif}, got {descs}")
            unw_arr = src.read(unw_idx).astype(np.float32)
            coh_arr = src.read(coh_idx).astype(np.float32)
            ls_arr = src.read(ls_idx) if ls_idx else None
            base_profile = src.profile.copy()
            bounds_wgs84 = [float(src.bounds.left), float(src.bounds.bottom), float(src.bounds.right), float(src.bounds.top)]

        valid_mask, qc_summary = build_quality_mask(
            coh_arr,
            unwrapped_phase=unw_arr,
            layover_shadow=ls_arr,
            min_coherence=settings.qc_thresholds.min_pair_coherence_unw,
        )
        los_mm = phase_to_los_mm(unw_arr, sign=1)
        los_mm_masked = np.where(valid_mask, los_mm, np.nan).astype(np.float32)

        single_profile = base_profile.copy()
        single_profile.update(count=1, dtype="float32", nodata=np.nan, compress="deflate")

        los_raw_tif = interim_dir / "los_disp_mm.tif"
        coh_raw_tif = interim_dir / "coherence.tif"
        with rasterio.open(los_raw_tif, "w", **single_profile) as dst:
            dst.write(los_mm_masked, 1)
        with rasterio.open(coh_raw_tif, "w", **single_profile) as dst:
            dst.write(coh_arr, 1)

        los_cog, los_ok = write_cog(los_raw_tif, out_dir / "pilot_los_disp_mm.cog.tif")
        coh_cog, coh_ok = write_cog(coh_raw_tif, out_dir / "pilot_coherence.cog.tif")
        if not (los_ok and coh_ok):
            raise RuntimeError("COG validation failed on pilot output")

        manifest.parameters["qc_summary"] = {
            "total_pixels": qc_summary.total_pixels,
            "valid_pixels": qc_summary.valid_pixels,
            "valid_fraction": qc_summary.valid_fraction,
            "mean_coherence": qc_summary.mean_coherence,
            "median_coherence": qc_summary.median_coherence,
            "band_descriptions": descs,
        }
        input_ids = [r.identifier for r in manifest.inputs]
        manifest.outputs.extend(
            [
                OutputProductRecord(
                    product_id=f"{run_id}_los_mm",
                    product_type="los_displacement_interferogram",
                    path=str(los_cog.relative_to(settings.project_root)),
                    unit="mm (LOS; sign=+1 raw SNAP Unw_Phase convention pending sign check)",
                    crs="EPSG:4326",
                    bounds_wgs84=bounds_wgs84,
                    valid_pixel_fraction=qc_summary.valid_fraction,
                    date_start=ref_b.start_time,
                    date_end=sec_b.start_time,
                    sha256=sha256_file(los_cog),
                    derived_from_ids=input_ids,
                ),
                OutputProductRecord(
                    product_id=f"{run_id}_coherence",
                    product_type="interferometric_coherence",
                    path=str(coh_cog.relative_to(settings.project_root)),
                    unit="dimensionless (0-1)",
                    crs="EPSG:4326",
                    bounds_wgs84=bounds_wgs84,
                    valid_pixel_fraction=qc_summary.valid_fraction,
                    date_start=ref_b.start_time,
                    date_end=sec_b.start_time,
                    sha256=sha256_file(coh_cog),
                    derived_from_ids=input_ids,
                ),
            ]
        )
        manifest.status = "completed"
    except Exception as exc:
        manifest.status = "failed"
        manifest.errors.append(str(exc))
        raise
    finally:
        manifest.completed_at = utc_now_iso()
        manifest_path = settings.resolve_path(settings.paths.processed_dir) / "manifests" / f"{run_id}.json"
        save_manifest(manifest, manifest_path)

    return manifest_path

def _ensure_poeorb_file(cdse: CDSEAdapter, burst: BurstItem, orb_dir: Path, token: str) -> tuple[Path, str]:
    import httpx

    orb = cdse.find_orbit_file(burst.platform, burst.start_time, orbit_type="AUX_POEORB")
    if not orb:
        raise RuntimeError(f"Missing AUX_POEORB for {burst.name}")
    orb_name = orb["Name"]
    fname = orb_name if orb_name.endswith(".EOF") else f"{orb_name}.EOF"
    orb_dir.mkdir(parents=True, exist_ok=True)
    out_orb = orb_dir / fname
    if not out_orb.exists():
        dl_url = f"https://zipper.dataspace.copernicus.eu/odata/v1/Products({orb['Id']})/$value"
        with httpx.Client(
            timeout=120.0,
            follow_redirects=True,
            headers={"Authorization": f"Bearer {token}", "User-Agent": "TehranSubsidenceObservatory/0.1"},
        ) as client:
            r = client.get(dl_url)
            r.raise_for_status()
            out_orb.write_bytes(r.content)
    return out_orb, fname


def run_native_pilot_pair(
    settings: Settings,
    start_iso: str = "2026-08-01T00:00:00Z",
    end_iso: str | None = None,
) -> Path:
    from tso.insar.native_tops import process_burst_pair_native
    from tso.metadata.provenance import InputSourceRecord

    snaphu_exe = find_snaphu_exe(settings.project_root)
    if snaphu_exe is None:
        raise FileNotFoundError("snaphu.exe not found in tools/snaphu/bin/snaphu.exe")
    if not settings.credentials.cdse_username or not settings.credentials.cdse_password:
        raise ValueError("CDSE credentials missing in .env")

    resolved_end = end_iso or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = f"pilot_native_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    manifest = RunManifest(
        run_id=run_id,
        phase="phase1_pilot",
        pipeline_version=f"{settings.project.pipeline_version}-native",
        software_versions={"engine": "native_tops_python", "snaphu": str(snaphu_exe)},
        parameters={
            "burst_id": settings.pilot.burst_id,
            "swath": settings.pilot.swath_identifier,
            "relative_orbit": settings.pilot.relative_orbit,
            "orbit_direction": settings.pilot.orbit_direction,
            "wavelength_m": SENTINEL1_C_WAVELENGTH_M,
        },
    )

    try:
        boundary_adapter = BoundaryAdapter(cache_dir=settings.resolve_path(settings.paths.cache_dir) / "boundaries")
        _, _, boundary_rec = boundary_adapter.ensure_tehran_boundaries(province_pcode=settings.aoi.province_pcode)
        manifest.inputs.append(boundary_rec)

        cdse = CDSEAdapter(odata_base=settings.sources.cdse.odata_base, token_url=settings.sources.cdse.token_url)
        bursts = cdse.search_bursts(
            burst_id=settings.pilot.burst_id,
            swath=settings.pilot.swath_identifier,
            orbit_direction=settings.pilot.orbit_direction,
            relative_orbit=settings.pilot.relative_orbit,
            polarization=settings.pilot.polarization,
            start_iso=start_iso,
            end_iso=resolved_end,
        )
        ref_b, sec_b = select_pilot_pair(bursts, max_temporal_baseline_days=settings.pilot.max_temporal_baseline_days)

        raw_bursts_dir = settings.resolve_path(settings.paths.raw_dir) / "sentinel1" / "pilot"
        ref_rec = cdse.download_burst_zip(
            ref_b, raw_bursts_dir, settings.credentials.cdse_username, settings.credentials.cdse_password
        )
        sec_rec = cdse.download_burst_zip(
            sec_b, raw_bursts_dir, settings.credentials.cdse_username, settings.credentials.cdse_password
        )
        manifest.inputs.extend([ref_rec, sec_rec])

        token = cdse.fetch_access_token(settings.credentials.cdse_username, settings.credentials.cdse_password)
        orb_dir = settings.resolve_path(settings.paths.raw_dir) / "orbits"
        ref_eof, ref_eof_name = _ensure_poeorb_file(cdse, ref_b, orb_dir, token)
        sec_eof, sec_eof_name = _ensure_poeorb_file(cdse, sec_b, orb_dir, token)
        manifest.inputs.extend(
            [
                InputSourceRecord(
                    source_name="CDSE AUX_POEORB",
                    url=settings.sources.cdse.odata_base,
                    identifier=ref_eof_name,
                    acquisition_date=ref_b.start_time,
                    license=settings.sources.cdse.license,
                    sha256=sha256_file(ref_eof),
                    local_path=str(ref_eof),
                ),
                InputSourceRecord(
                    source_name="CDSE AUX_POEORB",
                    url=settings.sources.cdse.odata_base,
                    identifier=sec_eof_name,
                    acquisition_date=sec_b.start_time,
                    license=settings.sources.cdse.license,
                    sha256=sha256_file(sec_eof),
                    local_path=str(sec_eof),
                ),
            ]
        )

        bounds = extract_geom_bounds(ref_b.geo_footprint, pad_deg=0.05)
        dem_adapter = CopernicusDemAdapter(
            cache_dir=settings.resolve_path(settings.paths.cache_dir) / "dem",
            cog_s3_base=settings.sources.copernicus_dem.cog_s3_base,
        )
        dem_recs = dem_adapter.ensure_tiles_for_bbox(bounds)
        manifest.inputs.extend(dem_recs)

        interim_dir = settings.resolve_path(settings.paths.interim_dir) / "pilot" / run_id
        logs_dir = settings.resolve_path(settings.paths.logs_dir) / run_id
        dem_mosaic = mosaic_dem_for_bounds(
            [Path(r.local_path) for r in dem_recs if r.local_path],
            bounds=bounds,
            out_tif=interim_dir / "pilot_dem_30m.tif",
        )

        res = process_burst_pair_native(
            ref_zip=Path(ref_rec.local_path or ""),
            sec_zip=Path(sec_rec.local_path or ""),
            ref_eof=ref_eof,
            sec_eof=sec_eof,
            dem_tif=dem_mosaic,
            snaphu_exe=snaphu_exe,
            work_dir=interim_dir,
            log_dir=logs_dir,
        )

        unw_geo = res["unwrapped_phase_rad"]
        coh_geo = res["coherence"]
        ls_geo = res["layover_shadow"]
        valid_mask, qc_summary = build_quality_mask(
            coh_geo,
            unwrapped_phase=unw_geo,
            layover_shadow=ls_geo,
            min_coherence=settings.qc_thresholds.min_pair_coherence_unw,
        )
        los_mm = phase_to_los_mm(unw_geo, wavelength_m=float(res["wavelength_m"]), sign=-1)
        los_masked = np.where(valid_mask, los_mm, np.nan).astype(np.float32)

        out_dir = settings.resolve_path(settings.paths.processed_dir) / "pilot" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        los_raw_tif = interim_dir / "pilot_los_disp_mm.tif"
        coh_raw_tif = interim_dir / "pilot_coherence.tif"

        profile = {
            "driver": "GTiff",
            "height": int(los_masked.shape[0]),
            "width": int(los_masked.shape[1]),
            "count": 1,
            "dtype": "float32",
            "crs": "EPSG:4326",
            "transform": res["transform"],
            "nodata": np.nan,
            "compress": "deflate",
        }
        with rasterio.open(los_raw_tif, "w", **profile) as dst:
            dst.write(los_masked, 1)
        with rasterio.open(coh_raw_tif, "w", **profile) as dst:
            dst.write(coh_geo.astype(np.float32), 1)

        los_cog, los_ok = write_cog(los_raw_tif, out_dir / "pilot_los_disp_mm.cog.tif")
        coh_cog, coh_ok = write_cog(coh_raw_tif, out_dir / "pilot_coherence.cog.tif")
        if not (los_ok and coh_ok):
            raise RuntimeError("COG validation failed")

        manifest.parameters["qc_summary"] = {
            "total_pixels": qc_summary.total_pixels,
            "valid_pixels": qc_summary.valid_pixels,
            "valid_fraction": qc_summary.valid_fraction,
            "mean_coherence": qc_summary.mean_coherence,
            "median_coherence": qc_summary.median_coherence,
            "p10_coherence": qc_summary.p10_coherence,
            "p90_coherence": qc_summary.p90_coherence,
            "radar_grid_shape": res["radar_grid_shape"],
        }
        input_ids = [r.identifier for r in manifest.inputs]
        manifest.outputs.extend(
            [
                OutputProductRecord(
                    product_id=f"{run_id}_los_mm",
                    product_type="los_displacement_interferogram",
                    path=str(los_cog.relative_to(settings.project_root)),
                    unit="mm (LOS; negative=away/subsidence, single-pair unreferenced)",
                    crs="EPSG:4326",
                    bounds_wgs84=res["bounds_wgs84"],
                    valid_pixel_fraction=qc_summary.valid_fraction,
                    date_start=ref_b.start_time,
                    date_end=sec_b.start_time,
                    sha256=sha256_file(los_cog),
                    derived_from_ids=input_ids,
                ),
                OutputProductRecord(
                    product_id=f"{run_id}_coherence",
                    product_type="interferometric_coherence",
                    path=str(coh_cog.relative_to(settings.project_root)),
                    unit="dimensionless (0-1)",
                    crs="EPSG:4326",
                    bounds_wgs84=res["bounds_wgs84"],
                    valid_pixel_fraction=qc_summary.valid_fraction,
                    date_start=ref_b.start_time,
                    date_end=sec_b.start_time,
                    sha256=sha256_file(coh_cog),
                    derived_from_ids=input_ids,
                ),
            ]
        )
        manifest.status = "completed"
    except Exception as exc:
        manifest.status = "failed"
        manifest.errors.append(str(exc))
        raise
    finally:
        manifest.completed_at = utc_now_iso()
        manifest_path = settings.resolve_path(settings.paths.processed_dir) / "manifests" / f"{run_id}.json"
        save_manifest(manifest, manifest_path)

    return manifest_path
