from __future__ import annotations

import subprocess
import time
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin
from scipy.interpolate import CubicSpline, RegularGridInterpolator
from scipy.ndimage import map_coordinates, uniform_filter

SPEED_OF_LIGHT_MPS = 299792458.0


@dataclass(frozen=True)
class OrbitTrajectory:
    epoch_utc: datetime
    t_sec: np.ndarray
    pos_ecef: np.ndarray
    vel_ecef: np.ndarray
    _pos_spl: CubicSpline
    _vel_spl: CubicSpline

    def evaluate(self, dt_sec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = np.asarray(dt_sec, dtype=np.float64)
        return self._pos_spl(t), self._vel_spl(t)


@dataclass(frozen=True)
class BurstMeta:
    zip_path: Path
    tiff_member: str
    mission_id: str
    pass_direction: str
    radar_frequency_hz: float
    wavelength_m: float
    range_sampling_rate_hz: float
    azimuth_time_interval_s: float
    slant_range_time_s: float
    prf_hz: float
    azimuth_steering_rate_deg_s: float
    lines: int
    samples: int
    burst_start_utc: datetime
    first_valid_line: int
    last_valid_line: int
    first_valid_sample: int
    last_valid_sample: int
    fm_t0_s: float
    fm_coeffs: tuple[float, float, float]
    dc_t0_s: float
    dc_coeffs: tuple[float, float, float]

    @property
    def range_pixel_spacing_m(self) -> float:
        return SPEED_OF_LIGHT_MPS / (2.0 * self.range_sampling_rate_hz)


def _parse_iso_naive_or_utc(ts: str) -> datetime:
    cleaned = ts.strip().replace("UTC=", "").replace("Z", "+00:00")
    dt = datetime.fromisoformat(cleaned)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def load_orbit_eof(eof_path: Path, ref_epoch: datetime, window_half_sec: float = 1800.0) -> OrbitTrajectory:
    root = ET.fromstring(eof_path.read_text(encoding="utf-8"))
    t_list: list[float] = []
    pos_list: list[list[float]] = []
    vel_list: list[list[float]] = []

    for osv in root.findall(".//List_of_OSVs/OSV"):
        utc_str = osv.findtext("UTC")
        if not utc_str:
            continue
        dt = _parse_iso_naive_or_utc(utc_str)
        rel_s = (dt - ref_epoch).total_seconds()
        if abs(rel_s) <= window_half_sec:
            t_list.append(rel_s)
            pos_list.append([
                float(osv.findtext("X") or 0.0),
                float(osv.findtext("Y") or 0.0),
                float(osv.findtext("Z") or 0.0),
            ])
            vel_list.append([
                float(osv.findtext("VX") or 0.0),
                float(osv.findtext("VY") or 0.0),
                float(osv.findtext("VZ") or 0.0),
            ])

    if len(t_list) < 8:
        raise ValueError(f"Insufficient orbit state vectors around {ref_epoch} in {eof_path}")

    t_arr = np.asarray(t_list, dtype=np.float64)
    order = np.argsort(t_arr)
    t_arr = t_arr[order]
    pos_arr = np.asarray(pos_list, dtype=np.float64)[order]
    vel_arr = np.asarray(vel_list, dtype=np.float64)[order]

    return OrbitTrajectory(
        epoch_utc=ref_epoch,
        t_sec=t_arr,
        pos_ecef=pos_arr,
        vel_ecef=vel_arr,
        _pos_spl=CubicSpline(t_arr, pos_arr, axis=0),
        _vel_spl=CubicSpline(t_arr, vel_arr, axis=0),
    )


def _select_nearest_poly(
    entries: list[ET.Element],
    poly_tag: str,
    target_time: datetime,
) -> tuple[float, tuple[float, float, float]]:
    best_dt = float("inf")
    best_t0 = 0.0
    best_coeffs = (0.0, 0.0, 0.0)
    for el in entries:
        t_str = el.findtext("azimuthTime")
        if not t_str:
            continue
        dt_s = abs((_parse_iso_naive_or_utc(t_str) - target_time).total_seconds())
        if dt_s < best_dt:
            best_dt = dt_s
            best_t0 = float(el.findtext("t0") or 0.0)
            raw_vals = [float(x) for x in (el.findtext(poly_tag) or "0").split()]
            padded = (raw_vals + [0.0, 0.0, 0.0])[:3]
            best_coeffs = (padded[0], padded[1], padded[2])
    return best_t0, best_coeffs


def load_burst_meta(zip_path: Path) -> BurstMeta:
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        ann_candidates = [
            n
            for n in names
            if "/annotation/" in n and n.endswith(".xml") and "calibration" not in n and "/rfi/" not in n
        ]
        tiff_candidates = [n for n in names if "/measurement/" in n and n.endswith(".tiff")]
        if not ann_candidates or not tiff_candidates:
            raise FileNotFoundError(f"Expected annotation XML and measurement TIFF inside {zip_path}")
        root = ET.fromstring(zf.read(ann_candidates[0]))

    burst_el = root.find(".//burstList/burst")
    if burst_el is None:
        raise ValueError(f"Missing burstList/burst in {zip_path}")

    burst_start_utc = _parse_iso_naive_or_utc(burst_el.findtext("azimuthTime") or "")
    fvs = [int(x) for x in (burst_el.findtext("firstValidSample") or "").split()]
    lvs = [int(x) for x in (burst_el.findtext("lastValidSample") or "").split()]
    valid_lines = [i for i, (a, b) in enumerate(zip(fvs, lvs)) if a >= 0 and b >= 0]
    if not valid_lines:
        raise ValueError(f"No valid lines in burst annotation of {zip_path}")

    radar_freq = float(root.findtext(".//radarFrequency") or 5.40500045433435e9)
    wavelength = SPEED_OF_LIGHT_MPS / radar_freq

    fm_t0, fm_coeffs = _select_nearest_poly(
        root.findall(".//azimuthFmRateList/azimuthFmRate"),
        "azimuthFmRatePolynomial",
        burst_start_utc,
    )
    dc_t0, dc_coeffs = _select_nearest_poly(
        root.findall(".//dopplerCentroid/dcEstimateList/dcEstimate"),
        "dataDcPolynomial",
        burst_start_utc,
    )

    return BurstMeta(
        zip_path=zip_path,
        tiff_member=tiff_candidates[0],
        mission_id=root.findtext(".//missionId") or "S1",
        pass_direction=root.findtext(".//pass") or "Descending",
        radar_frequency_hz=radar_freq,
        wavelength_m=wavelength,
        range_sampling_rate_hz=float(root.findtext(".//rangeSamplingRate") or 0.0),
        azimuth_time_interval_s=float(root.findtext(".//azimuthTimeInterval") or 0.0),
        slant_range_time_s=float(root.findtext(".//slantRangeTime") or 0.0),
        prf_hz=float(root.findtext(".//prf") or 0.0),
        azimuth_steering_rate_deg_s=float(root.findtext(".//azimuthSteeringRate") or 0.0),
        lines=int(root.findtext(".//numberOfLines") or 0),
        samples=int(root.findtext(".//numberOfSamples") or 0),
        burst_start_utc=burst_start_utc,
        first_valid_line=valid_lines[0],
        last_valid_line=valid_lines[-1],
        first_valid_sample=max(fvs[i] for i in valid_lines),
        last_valid_sample=min(lvs[i] for i in valid_lines),
        fm_t0_s=fm_t0,
        fm_coeffs=fm_coeffs,
        dc_t0_s=dc_t0,
        dc_coeffs=dc_coeffs,
    )


def read_burst_slc(meta: BurstMeta) -> np.ndarray:
    vsi_path = f"/vsizip/{meta.zip_path.resolve().as_posix()}/{meta.tiff_member}"
    with rasterio.open(vsi_path) as src:
        return src.read(1).astype(np.complex64, copy=False)


def solve_zero_doppler_ecef(
    targets_ecef: np.ndarray,
    orbit: OrbitTrajectory,
    t_init_s: float = 0.0,
    n_iter: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve zero-Doppler (t_az, slant_range_m) for target ECEF points (..., 3)."""
    orig_shape = targets_ecef.shape[:-1]
    pts = targets_ecef.reshape(-1, 3)
    t = np.full(pts.shape[0], float(t_init_s), dtype=np.float64)

    for _ in range(n_iter):
        pos, vel = orbit.evaluate(t)
        diff = pos - pts
        f = np.einsum("ij,ij->i", diff, vel)
        v_sq = np.einsum("ij,ij->i", vel, vel)
        dt = -f / np.maximum(v_sq, 1.0)
        t += dt
        if np.max(np.abs(dt)) < 1e-9:
            break

    pos_final, _ = orbit.evaluate(t)
    slant_range = np.linalg.norm(pos_final - pts, axis=-1)
    return t.reshape(orig_shape), slant_range.reshape(orig_shape)


def lonlat_height_to_ecef(lon: np.ndarray, lat: np.ndarray, h_m: np.ndarray) -> np.ndarray:
    transformer = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
    x, y, z = transformer.transform(lon, lat, h_m)
    return np.stack([x, y, z], axis=-1)


def ecef_to_lonlat_height(ecef: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    transformer = Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True)
    lon, lat, h = transformer.transform(ecef[..., 0], ecef[..., 1], ecef[..., 2])
    return np.asarray(lon), np.asarray(lat), np.asarray(h)


def orbit_speed_at_mid_burst(meta: BurstMeta, orbit: OrbitTrajectory) -> float:
    """Return satellite ECEF speed (m/s) at burst mid-azimuth time from orbit state spline."""
    eta_mid = 0.5 * (meta.lines - 1) * meta.azimuth_time_interval_s
    vel_vec = orbit._pos_spl(np.float64(eta_mid), 1)
    return float(np.linalg.norm(vel_vec))


def compute_los_unit_vectors(
    orbit: OrbitTrajectory,
    t_geo: np.ndarray,
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    h_m: np.ndarray | float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return target-to-satellite LOS unit vectors (e_east, e_north, e_up) in local ENU.

    With positive displacement toward satellite (subsidence < 0),
    ``disp_los = e_east * d_east + e_north * d_north + e_up * d_up``.
    """
    t_arr = np.asarray(t_geo, dtype=np.float64)
    lon_arr = np.asarray(lon_deg, dtype=np.float64)
    lat_arr = np.asarray(lat_deg, dtype=np.float64)
    h_arr = np.broadcast_to(np.asarray(h_m, dtype=np.float64), lon_arr.shape).astype(np.float64)

    valid = np.isfinite(t_arr) & np.isfinite(lon_arr) & np.isfinite(lat_arr) & np.isfinite(h_arr)
    e_east = np.full(lon_arr.shape, np.nan, dtype=np.float32)
    e_north = np.full(lon_arr.shape, np.nan, dtype=np.float32)
    e_up = np.full(lon_arr.shape, np.nan, dtype=np.float32)
    if not np.any(valid):
        return e_east, e_north, e_up

    tgt_ecef = lonlat_height_to_ecef(lon_arr[valid], lat_arr[valid], h_arr[valid])
    sat_pos, _ = orbit.evaluate(t_arr[valid])
    vec = sat_pos - tgt_ecef
    norm = np.maximum(np.linalg.norm(vec, axis=-1, keepdims=True), 1.0)
    u = vec / norm

    lam = np.deg2rad(lon_arr[valid])
    phi = np.deg2rad(lat_arr[valid])
    sin_l, cos_l = np.sin(lam), np.cos(lam)
    sin_p, cos_p = np.sin(phi), np.cos(phi)

    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
    e_east[valid] = (-sin_l * ux + cos_l * uy).astype(np.float32)
    e_north[valid] = (-sin_p * cos_l * ux - sin_p * sin_l * uy + cos_p * uz).astype(np.float32)
    e_up[valid] = (cos_p * cos_l * ux + cos_p * sin_l * uy + sin_p * uz).astype(np.float32)
    return e_east, e_north, e_up


def compute_tops_ramp_phase(
    meta: BurstMeta,
    line_idx: np.ndarray,
    sample_idx: np.ndarray,
    v_sat_mps: float = 7594.0,
) -> np.ndarray:
    """Compute TOPS azimuth phase ramp phi(eta, tau) in radians for deramp/reramp.

    Sentinel-1 TOPS steers the antenna at angular rate k_psi > 0 (deg/s), yielding
    a positive beam-sweep Doppler rate ks = +(2 * v_sat * k_psi) / lambda and
    positive azimuth chirp rate kt = (ka * ks) / (ka - ks) (~ +1500 Hz/s in IW).
    """
    tau = meta.slant_range_time_s + sample_idx.astype(np.float64) / meta.range_sampling_rate_hz
    eta_mid = 0.5 * (meta.lines - 1) * meta.azimuth_time_interval_s
    eta = line_idx.astype(np.float64) * meta.azimuth_time_interval_s - eta_mid

    k_psi = np.deg2rad(meta.azimuth_steering_rate_deg_s)
    dt_fm = tau - meta.fm_t0_s
    ka = meta.fm_coeffs[0] + meta.fm_coeffs[1] * dt_fm + meta.fm_coeffs[2] * (dt_fm**2)

    dt_dc = tau - meta.dc_t0_s
    f_dc = meta.dc_coeffs[0] + meta.dc_coeffs[1] * dt_dc + meta.dc_coeffs[2] * (dt_dc**2)

    ks = (2.0 * float(v_sat_mps) * k_psi) / meta.wavelength_m
    denom = np.where(np.abs(ka - ks) > 1e-3, ka - ks, 1e-3)
    kt = (ka * ks) / denom

    eta_ref = np.where(np.abs(kt) > 1e-3, -f_dc / kt, 0.0)
    return np.pi * kt * ((eta - eta_ref) ** 2)


def forward_geolocate_radar_grid(
    meta: BurstMeta,
    orbit: OrbitTrajectory,
    line_vec: np.ndarray,
    sample_vec: np.ndarray,
    dem_interp: RegularGridInterpolator,
    h_init_m: float = 1100.0,
    n_iter: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward Range-Doppler geolocation onto WGS84 DEM for right-looking radar."""
    t_az = line_vec.astype(np.float64) * meta.azimuth_time_interval_s
    pos, vel = orbit.evaluate(t_az)  # (L, 3)

    tau = meta.slant_range_time_s + sample_vec.astype(np.float64) / meta.range_sampling_rate_hz
    slant_r = 0.5 * SPEED_OF_LIGHT_MPS * tau  # (S,)

    # Orthonormal TCN-like frame per azimuth line:
    # u_az = v / |v|, u_nadir = -pos / |pos|, u_right = u_az x (-u_nadir)
    # Wait: For right-looking antenna, cross_right = (vel x (-pos)) normalized points starboard (right of velocity).
    u_az = vel / np.linalg.norm(vel, axis=-1, keepdims=True)
    u_up = pos / np.linalg.norm(pos, axis=-1, keepdims=True)
    # Right-looking SAR: starboard unit vector = u_az x u_up
    u_right = np.cross(u_az, u_up)
    u_right /= np.linalg.norm(u_right, axis=-1, keepdims=True)
    # Nadir vector in zero-Doppler plane perpendicular to u_az and u_right (points inward toward Earth center)
    u_nadir = np.cross(u_az, u_right)
    u_nadir /= np.linalg.norm(u_nadir, axis=-1, keepdims=True)

    a_wgs = 6378137.0
    b_wgs = 6356752.314245

    h_cur = np.full((line_vec.size, sample_vec.size), float(h_init_m), dtype=np.float64)
    p_norm = np.linalg.norm(pos, axis=-1)[:, None]  # (L, 1)
    p_perp = -np.einsum("ij,ij->i", pos, u_nadir)[:, None]
    r_grid = slant_r[None, :]  # (1, S)

    lon_out = np.empty_like(h_cur)
    lat_out = np.empty_like(h_cur)

    for _ in range(n_iter):
        r_earth = 6371000.0 + h_cur
        # Approximate local radius using last lat if available, else mean 35.5 deg
        cos_theta = np.clip((p_norm**2 + r_grid**2 - r_earth**2) / (2.0 * p_perp * r_grid), -0.999, 0.999)
        sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta**2))

        # Wait: target ECEF = pos + r * (cos_theta * u_nadir + sin_theta * u_right)
        # Wait: cos(look) = <(pos - tgt), pos> / (r * |pos|); since u_nadir points roughly -pos,
        # pos - tgt = -r * cos_theta * u_nadir - r * sin_theta * u_right
        tgt = (
            pos[:, None, :]
            + (r_grid * cos_theta)[:, :, None] * u_nadir[:, None, :]
            + (r_grid * sin_theta)[:, :, None] * u_right[:, None, :]
        )
        # Snap radially onto exact WGS84 ellipsoid + h_cur
        lon_out, lat_out, h_ell = ecef_to_lonlat_height(tgt)
        # Update DEM height at (lat_out, lon_out)
        dem_h = dem_interp(np.column_stack([lat_out.ravel(), lon_out.ravel()])).reshape(h_cur.shape)
        valid_dem = np.isfinite(dem_h)
        h_target = np.where(valid_dem, dem_h, h_init_m)
        # Adjust radius effectively using ellipsoid correction
        rad_ell_corr = h_ell - h_cur
        _ = a_wgs, b_wgs, rad_ell_corr
        h_cur = h_target + (h_cur - h_ell) * 0.0  # keep direct DEM height and refine R_earth with true |tgt| below
        # True ECEF distance from center for (lon_out, lat_out, h_target):
        true_ecef = lonlat_height_to_ecef(lon_out, lat_out, h_target)
        r_true_earth = np.linalg.norm(true_ecef, axis=-1)
        cos_theta2 = np.clip((p_norm**2 + r_grid**2 - r_true_earth**2) / (2.0 * p_perp * r_grid), -0.999, 0.999)
        sin_theta2 = np.sqrt(np.maximum(0.0, 1.0 - cos_theta2**2))
        tgt = (
            pos[:, None, :]
            + (r_grid * cos_theta2)[:, :, None] * u_nadir[:, None, :]
            + (r_grid * sin_theta2)[:, :, None] * u_right[:, None, :]
        )
        lon_out, lat_out, _ = ecef_to_lonlat_height(tgt)
        h_cur = dem_interp(np.column_stack([lat_out.ravel(), lon_out.ravel()])).reshape(h_cur.shape)
        h_cur = np.where(np.isfinite(h_cur), h_cur, h_init_m)

    return lon_out, lat_out, h_cur


def goldstein_filter(
    complex_ifg: np.ndarray,
    alpha: float = 0.65,
    patch_size: int = 32,
    overlap: int = 16,
) -> np.ndarray:
    """Adaptive Goldstein spectral phase filter on complex multilooked interferogram."""
    rows, cols = complex_ifg.shape
    step = patch_size - overlap
    if step <= 0:
        raise ValueError("patch_size must exceed overlap")

    wy = 0.08 + 0.92 * np.hanning(patch_size)
    wx = 0.08 + 0.92 * np.hanning(patch_size)
    win = np.outer(wy, wx).astype(np.float32)

    acc = np.zeros((rows, cols), dtype=np.complex64)
    wsum = np.zeros((rows, cols), dtype=np.float32)

    y_starts = list(range(0, max(1, rows - patch_size + 1), step))
    if y_starts[-1] + patch_size < rows:
        y_starts.append(max(0, rows - patch_size))
    x_starts = list(range(0, max(1, cols - patch_size + 1), step))
    if x_starts[-1] + patch_size < cols:
        x_starts.append(max(0, cols - patch_size))

    for y0 in y_starts:
        y1 = min(y0 + patch_size, rows)
        h = y1 - y0
        for x0 in x_starts:
            x1 = min(x0 + patch_size, cols)
            w = x1 - x0
            patch = np.zeros((patch_size, patch_size), dtype=np.complex64)
            sub = complex_ifg[y0:y1, x0:x1]
            patch[:h, :w] = np.where(np.isfinite(sub), sub, 0.0 + 0.0j)

            spec = np.fft.fft2(patch)
            amp = uniform_filter(np.abs(spec), size=3, mode="wrap")
            max_amp = float(np.max(amp))
            if max_amp > 0:
                filt_spec = spec * ((amp / max_amp) ** alpha)
                filtered = np.fft.ifft2(filt_spec).astype(np.complex64)
            else:
                filtered = patch

            acc[y0:y1, x0:x1] += filtered[:h, :w] * win[:h, :w]
            wsum[y0:y1, x0:x1] += win[:h, :w]

    valid = wsum > 1e-8
    out = np.full((rows, cols), np.nan + 0j, dtype=np.complex64)
    out[valid] = acc[valid] / wsum[valid]
    return out


def _block_mean(arr: np.ndarray, fy: int, fx: int) -> np.ndarray:
    rows, cols = arr.shape
    ny = rows // fy
    nx = cols // fx
    trimmed = arr[: ny * fy, : nx * fx]
    reshaped = trimmed.reshape(ny, fy, nx, fx)
    with np.errstate(invalid="ignore"):
        return np.nanmean(reshaped, axis=(1, 3))


def run_snaphu_unwrap(
    filtered_ifg: np.ndarray,
    coherence: np.ndarray,
    snaphu_exe: Path,
    work_dir: Path,
    log_file: Path,
    n_rg_looks: int = 10,
    n_az_looks: int = 2,
) -> np.ndarray:
    work_dir.mkdir(parents=True, exist_ok=True)
    nrows, ncols = filtered_ifg.shape

    phase = np.angle(np.where(np.isfinite(filtered_ifg), filtered_ifg, 0.0 + 0.0j)).astype(np.float32)
    amp = np.abs(np.where(np.isfinite(filtered_ifg), filtered_ifg, 0.0 + 0.0j)).astype(np.float32)
    coh_clean = np.clip(np.where(np.isfinite(coherence), coherence, 0.0), 0.0, 1.0).astype(np.float32)

    phase_file = work_dir / "wrapped_phase.flt"
    amp_file = work_dir / "amp.flt"
    coh_file = work_dir / "corr.flt"
    unw_file = work_dir / "unwrapped.flt"
    conf_file = work_dir / "snaphu.conf"

    phase.tofile(phase_file)
    amp.tofile(amp_file)
    coh_clean.tofile(coh_file)

    conf_text = f"""STATCOSTMODE DEFO
INFILE {phase_file.name}
LINELENGTH {ncols}
OUTFILE {unw_file.name}
CORRFILE {coh_file.name}
AMPFILE {amp_file.name}
INFILEFORMAT FLOAT_DATA
OUTFILEFORMAT FLOAT_DATA
AMPFILEFORMAT FLOAT_DATA
CORRFILEFORMAT FLOAT_DATA
INITMETHOD MCF
NCORRLOOKS {max(1, round((n_rg_looks * n_az_looks) / 2.2))}
NTILEROW 1
NTILECOL 1
"""
    conf_file.write_text(conf_text, encoding="utf-8")

    cmd = [str(snaphu_exe), "-f", conf_file.name]
    proc = subprocess.run(cmd, cwd=str(work_dir), capture_output=True, text=True, check=False)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_text = "\n".join([
        f"CMD: {' '.join(cmd)}",
        f"RC: {proc.returncode}",
        "--- STDOUT ---",
        proc.stdout,
        "--- STDERR ---",
        proc.stderr,
        "",
    ])
    log_file.write_text(log_text, encoding="utf-8")
    if proc.returncode != 0 or not unw_file.exists():
        raise RuntimeError(f"SNAPHU failed ({proc.returncode}). See {log_file}")

    unw = np.fromfile(unw_file, dtype=np.float32)
    if unw.size != nrows * ncols:
        raise RuntimeError(f"Unexpected unwrapped size {unw.size} != {nrows * ncols}")
    return unw.reshape((nrows, ncols))


def process_burst_pair_native(
    ref_zip: Path,
    sec_zip: Path,
    ref_eof: Path,
    sec_eof: Path,
    dem_tif: Path,
    snaphu_exe: Path,
    work_dir: Path,
    log_dir: Path,
    n_rg_looks: int = 10,
    n_az_looks: int = 2,
    coherence_win: tuple[int, int] = (5, 11),
    out_pixel_deg: float = 0.0003,
) -> dict[str, object]:
    """Fast Single-Burst Native Python + SNAPHU TOPS InSAR pipeline on WGS84 DEM."""
    t_start = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)

    print("  [1/5] Loading burst metadata, orbits, and DEM...", flush=True)
    meta1 = load_burst_meta(ref_zip)
    meta2 = load_burst_meta(sec_zip)
    orb1 = load_orbit_eof(ref_eof, meta1.burst_start_utc)
    orb2 = load_orbit_eof(sec_eof, meta2.burst_start_utc)

    with rasterio.open(dem_tif) as dem_src:
        dem_arr = dem_src.read(1).astype(np.float64)
        dem_nodata = dem_src.nodata if dem_src.nodata is not None else -32768.0
        dem_arr = np.where(np.isfinite(dem_arr) & (dem_arr > -1000.0) & (dem_arr != dem_nodata), dem_arr, np.nan)
        cols_d = np.arange(dem_src.width, dtype=np.float64)
        rows_d = np.arange(dem_src.height, dtype=np.float64)
        lon_vec = dem_src.transform.c + (cols_d + 0.5) * dem_src.transform.a
        lat_vec = dem_src.transform.f + (rows_d + 0.5) * dem_src.transform.e
        dem_bounds = dem_src.bounds

    lat_asc = lat_vec[::-1] if lat_vec[0] > lat_vec[-1] else lat_vec
    dem_asc = dem_arr[::-1, :] if lat_vec[0] > lat_vec[-1] else dem_arr
    h_med = float(np.nanmedian(dem_asc)) if np.any(np.isfinite(dem_asc)) else 1100.0
    dem_interp = RegularGridInterpolator((lat_asc, lon_vec), dem_asc, method="linear", bounds_error=False, fill_value=np.nan)

    print("  [2/5] Forward-geolocating radar grid & solving secondary coregistration...", flush=True)
    c_lines = np.linspace(0, meta1.lines - 1, 96)
    c_samps = np.linspace(0, meta1.samples - 1, 160)
    lon_c, lat_c, h_c = forward_geolocate_radar_grid(meta1, orb1, c_lines, c_samps, dem_interp, h_init_m=h_med)

    ecefs_c = lonlat_height_to_ecef(lon_c, lat_c, h_c)
    t1_c, r1_c = solve_zero_doppler_ecef(ecefs_c, orb1, t_init_s=0.5 * meta1.lines * meta1.azimuth_time_interval_s)
    t2_c, r2_c = solve_zero_doppler_ecef(ecefs_c, orb2, t_init_s=0.5 * meta2.lines * meta2.azimuth_time_interval_s)
    _ = t1_c

    line2_c = t2_c / meta2.azimuth_time_interval_s
    samp2_c = ((2.0 * r2_c / SPEED_OF_LIGHT_MPS) - meta2.slant_range_time_s) * meta2.range_sampling_rate_hz
    dr_c = r1_c - r2_c

    # Fast separable bilinear map_coordinates from (96 x 160) coarse radar grid to full (lines x samples)
    scale_l = (len(c_lines) - 1) / max(1, meta1.lines - 1)
    scale_s = (len(c_samps) - 1) / max(1, meta1.samples - 1)
    fl = np.arange(meta1.lines, dtype=np.float32)[:, None] * np.float32(scale_l)
    fs = np.arange(meta1.samples, dtype=np.float32)[None, :] * np.float32(scale_s)
    coords_coarse = np.array([np.broadcast_to(fl, (meta1.lines, meta1.samples)), np.broadcast_to(fs, (meta1.lines, meta1.samples))])

    line2_full = map_coordinates(line2_c.astype(np.float32), coords_coarse, order=1, mode="nearest")
    samp2_full = map_coordinates(samp2_c.astype(np.float32), coords_coarse, order=1, mode="nearest")
    dr_full = map_coordinates(dr_c, coords_coarse.astype(np.float64), order=1, mode="nearest")

    print("  [3/5] Reading SLCs, coregistering, multilooking & estimating coherence...", flush=True)
    slc1 = read_burst_slc(meta1)
    slc2 = read_burst_slc(meta2)

    valid_mask_1 = np.zeros((meta1.lines, meta1.samples), dtype=bool)
    valid_mask_1[
        meta1.first_valid_line : meta1.last_valid_line + 1,
        meta1.first_valid_sample : meta1.last_valid_sample + 1,
    ] = True

    # Coregister slc2 using TOPS deramp -> fast C-level cubic map_coordinates -> reramp
    l2_grid = np.arange(meta2.lines, dtype=np.float64)[:, None]
    s2_grid = np.arange(meta2.samples, dtype=np.float64)[None, :]
    ramp_src = compute_tops_ramp_phase(meta2, l2_grid, s2_grid)
    slc2_deramp = slc2 * np.exp(-1j * ramp_src).astype(np.complex64)

    in_bounds = (
        (line2_full >= 1.0)
        & (line2_full <= meta2.lines - 2.0)
        & (samp2_full >= 1.0)
        & (samp2_full <= meta2.samples - 2.0)
    )
    coords_slc2 = np.array([line2_full, samp2_full], dtype=np.float32)
    re2 = map_coordinates(slc2_deramp.real, coords_slc2, order=3, mode="constant", cval=0.0)
    im2 = map_coordinates(slc2_deramp.imag, coords_slc2, order=3, mode="constant", cval=0.0)
    slc2_reg = (re2 + 1j * im2).astype(np.complex64)
    slc2_reg *= np.exp(1j * compute_tops_ramp_phase(meta2, line2_full, samp2_full)).astype(np.complex64)

    valid_slc = valid_mask_1 & in_bounds
    geom_phase = (4.0 * np.pi / meta1.wavelength_m) * dr_full
    c1 = np.where(valid_slc, slc1, 0.0 + 0.0j).astype(np.complex64)
    c2 = np.where(valid_slc, slc2_reg, 0.0 + 0.0j).astype(np.complex64)
    ifg_full = (c1 * np.conj(c2)) * np.exp(+1j * np.where(valid_slc, geom_phase, 0.0)).astype(np.complex64)

    ifg_ml = _block_mean(ifg_full, n_az_looks, n_rg_looks).astype(np.complex64)
    i1_ml = _block_mean((np.abs(c1) ** 2).astype(np.float32), n_az_looks, n_rg_looks)
    i2_ml = _block_mean((np.abs(c2) ** 2).astype(np.float32), n_az_looks, n_rg_looks)

    win_az, win_rg = coherence_win
    num_re = uniform_filter(ifg_ml.real.astype(np.float64), size=(win_az, win_rg), mode="nearest")
    num_im = uniform_filter(ifg_ml.imag.astype(np.float64), size=(win_az, win_rg), mode="nearest")
    den_1 = np.maximum(uniform_filter(i1_ml.astype(np.float64), size=(win_az, win_rg), mode="nearest"), 0.0)
    den_2 = np.maximum(uniform_filter(i2_ml.astype(np.float64), size=(win_az, win_rg), mode="nearest"), 0.0)
    coh_ml = (np.hypot(num_re, num_im) / np.maximum(np.sqrt(den_1 * den_2), 1e-12)).astype(np.float32)
    coh_ml = np.clip(coh_ml, 0.0, 1.0)

    valid_ml = _block_mean(valid_slc.astype(np.float32), n_az_looks, n_rg_looks) > 0.5
    ifg_ml = np.where(valid_ml, ifg_ml, np.nan + 0j)
    coh_ml = np.where(valid_ml, coh_ml, np.nan)

    print(
        f"  [4/5] Goldstein filtering & SNAPHU unwrapping (mean_coh={float(np.nanmean(coh_ml)):.3f}, grid={ifg_ml.shape})...",
        flush=True,
    )
    ifg_filt = goldstein_filter(ifg_ml, alpha=0.65, patch_size=32, overlap=16)
    unw_rad = run_snaphu_unwrap(
        ifg_filt,
        coh_ml,
        snaphu_exe=snaphu_exe,
        work_dir=work_dir / "snaphu",
        log_file=log_dir / "snaphu.log",
        n_rg_looks=n_rg_looks,
        n_az_looks=n_az_looks,
    )
    unw_rad = np.where(valid_ml, unw_rad, np.nan).astype(np.float32)

    print("  [5/5] Geocoding unwrapped phase & coherence via direct zero-Doppler (WGS84 30m)...", flush=True)
    print(f"    Geolocated footprint lon=({lon_c.min():.4f}..{lon_c.max():.4f}), lat=({lat_c.min():.4f}..{lat_c.max():.4f})", flush=True)
    west = max(float(np.nanmin(lon_c)), float(dem_bounds.left))
    east = min(float(np.nanmax(lon_c)), float(dem_bounds.right))
    south = max(float(np.nanmin(lat_c)), float(dem_bounds.bottom))
    north = min(float(np.nanmax(lat_c)), float(dem_bounds.top))
    if east <= west or north <= south:
        raise RuntimeError(f"Empty overlap between radar footprint ({lon_c.min():.3f},{lat_c.min():.3f},{lon_c.max():.3f},{lat_c.max():.3f}) and DEM ({dem_bounds})")

    out_cols = max(16, int(np.ceil((east - west) / out_pixel_deg)))
    out_rows = max(16, int(np.ceil((north - south) / out_pixel_deg)))
    out_lon = west + (np.arange(out_cols, dtype=np.float64) + 0.5) * out_pixel_deg
    out_lat = north - (np.arange(out_rows, dtype=np.float64) + 0.5) * out_pixel_deg
    gx, gy = np.meshgrid(out_lon, out_lat)

    h_geo = dem_interp(np.column_stack([gy.ravel(), gx.ravel()])).reshape(gx.shape)
    valid_dem_geo = np.isfinite(h_geo)
    ecefs_geo = lonlat_height_to_ecef(gx, gy, np.where(valid_dem_geo, h_geo, h_med))
    t_geo, r_geo = solve_zero_doppler_ecef(ecefs_geo, orb1, t_init_s=0.5 * meta1.lines * meta1.azimuth_time_interval_s)

    ml_y = ((t_geo / meta1.azimuth_time_interval_s) - 0.5 * (n_az_looks - 1)) / float(n_az_looks)
    ml_x = ((((2.0 * r_geo / SPEED_OF_LIGHT_MPS) - meta1.slant_range_time_s) * meta1.range_sampling_rate_hz) - 0.5 * (n_rg_looks - 1)) / float(n_rg_looks)

    unw_clean = np.where(valid_ml & np.isfinite(unw_rad), unw_rad, 0.0).astype(np.float32)
    coh_clean = np.where(valid_ml & np.isfinite(coh_ml), coh_ml, 0.0).astype(np.float32)
    v_clean = valid_ml.astype(np.float32)

    ml_coords = np.array([ml_y, ml_x], dtype=np.float32)
    in_ml = (
        valid_dem_geo
        & (ml_y >= 0.0)
        & (ml_y <= unw_rad.shape[0] - 1.0)
        & (ml_x >= 0.0)
        & (ml_x <= unw_rad.shape[1] - 1.0)
    )
    unw_geo = map_coordinates(unw_clean, ml_coords, order=1, mode="constant", cval=np.nan)
    coh_geo = map_coordinates(coh_clean, ml_coords, order=1, mode="constant", cval=np.nan)
    v_geo = map_coordinates(v_clean, ml_coords, order=1, mode="constant", cval=0.0) > 0.95

    unw_geo = np.where(in_ml & v_geo, unw_geo, np.nan).astype(np.float32)
    coh_geo = np.where(in_ml & v_geo, coh_geo, np.nan).astype(np.float32)

    dy_m = out_pixel_deg * 111320.0
    dx_m = out_pixel_deg * 111320.0 * np.cos(np.deg2rad(np.nanmean(out_lat)))
    dh_dy, dh_dx = np.gradient(np.where(valid_dem_geo, h_geo, h_med), dy_m, dx_m)
    slope_deg = np.rad2deg(np.arctan(np.hypot(dh_dx, dh_dy)))
    steep_mask = np.where(np.isfinite(slope_deg) & (slope_deg > 35.0), 1, 0).astype(np.uint8)

    print(f"  [Done] Native burst pair completed in {time.perf_counter() - t_start:.1f}s", flush=True)
    return {
        "unwrapped_phase_rad": unw_geo,
        "coherence": coh_geo,
        "layover_shadow": steep_mask,
        "transform": from_origin(west, north, out_pixel_deg, out_pixel_deg),
        "bounds_wgs84": [west, south, east, north],
        "meta1_start": meta1.burst_start_utc.isoformat(),
        "meta2_start": meta2.burst_start_utc.isoformat(),
        "wavelength_m": meta1.wavelength_m,
        "radar_grid_shape": [int(unw_rad.shape[0]), int(unw_rad.shape[1])],
    }
