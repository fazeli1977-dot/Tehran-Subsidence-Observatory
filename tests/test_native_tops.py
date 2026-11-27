from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tso.insar.native_tops import (
    compute_tops_ramp_phase,
    goldstein_filter,
    load_burst_meta,
    load_orbit_eof,
    lonlat_height_to_ecef,
    orbit_speed_at_mid_burst,
    read_burst_slc,
    solve_zero_doppler_ecef,
)


def _find_matching_eof(eofs: list[Path], burst_dt) -> Path:
    day = burst_dt.strftime("%Y%m%d")
    for p in eofs:
        if day in p.name:
            return p
    # Fallback: check V_start_end timestamps in filename
    ts = burst_dt.strftime("%Y%m%dT%H%M%S")
    for p in eofs:
        if "_V" in p.name:
            win = p.stem.split("_V")[-1]
            parts = win.split("_")
            if len(parts) == 2 and parts[0] <= ts <= parts[1]:
                return p
    return eofs[0]


def test_lonlat_height_to_ecef_tehran() -> None:
    ecef = lonlat_height_to_ecef(
        np.array([51.3890]),
        np.array([35.6892]),
        np.array([1200.0]),
    )
    r = float(np.linalg.norm(ecef[0]))
    assert 6365000.0 < r < 6380000.0


def test_goldstein_filter_preserves_linear_phase() -> None:
    yy, xx = np.mgrid[0:64, 0:64]
    phase = 0.2 * xx + 0.1 * yy
    noisy = np.exp(1j * phase).astype(np.complex64)
    filtered = goldstein_filter(noisy, alpha=0.6, patch_size=32, overlap=16)
    err = np.angle(filtered * np.exp(-1j * phase))
    assert float(np.median(np.abs(err))) < 0.05


def test_real_orbit_and_burst_meta_if_cached() -> None:
    zips = sorted(Path("data/raw/sentinel1/pilot").glob("*.zip"))
    eofs = sorted(Path("data/raw/orbits").glob("*.EOF"))
    if not zips or not eofs:
        pytest.skip("Real pilot files not cached")

    meta = load_burst_meta(zips[0])
    orbit = load_orbit_eof(_find_matching_eof(eofs, meta.burst_start_utc), meta.burst_start_utc)

    # Center of pilot area near Robat-Karim / Shahriar
    tgt = lonlat_height_to_ecef(np.array([51.15]), np.array([35.50]), np.array([1050.0]))
    t_az, r_m = solve_zero_doppler_ecef(tgt, orbit, t_init_s=1.5)

    line = float(t_az[0]) / meta.azimuth_time_interval_s
    sample = ((float(r_m[0]) * 2.0 / 299792458.0) - meta.slant_range_time_s) * meta.range_sampling_rate_hz

    assert 0 <= line < meta.lines
    assert 0 <= sample < meta.samples


def test_forward_geolocate_right_looking_matches_tehran() -> None:
    from scipy.interpolate import RegularGridInterpolator

    from tso.insar.native_tops import forward_geolocate_radar_grid

    zips = sorted(Path("data/raw/sentinel1/pilot").glob("*.zip"))
    eofs = sorted(Path("data/raw/orbits").glob("*.EOF"))
    if not zips or not eofs:
        pytest.skip("Real pilot files not cached")

    meta = load_burst_meta(zips[0])
    orbit = load_orbit_eof(_find_matching_eof(eofs, meta.burst_start_utc), meta.burst_start_utc)
    dem_interp = RegularGridInterpolator(
        (np.array([34.0, 37.0]), np.array([49.0, 54.0])),
        np.full((2, 2), 1100.0),
        bounds_error=False,
        fill_value=1100.0,
    )
    lon_c, lat_c, _ = forward_geolocate_radar_grid(
        meta, orbit, np.array([750.0]), np.array([12000.0]), dem_interp, h_init_m=1100.0
    )
    assert 50.5 < float(lon_c[0, 0]) < 52.0
    assert 35.0 < float(lat_c[0, 0]) < 36.2


def test_forward_inverse_roundtrip_subpixel() -> None:
    from scipy.interpolate import RegularGridInterpolator

    from tso.insar.native_tops import SPEED_OF_LIGHT_MPS, forward_geolocate_radar_grid

    zips = sorted(Path("data/raw/sentinel1/pilot").glob("*.zip"))
    eofs = sorted(Path("data/raw/orbits").glob("*.EOF"))
    if not zips or not eofs:
        pytest.skip("Real pilot files not cached")

    meta = load_burst_meta(zips[0])
    orbit = load_orbit_eof(_find_matching_eof(eofs, meta.burst_start_utc), meta.burst_start_utc)
    dem_interp = RegularGridInterpolator(
        (np.array([34.0, 37.0]), np.array([49.0, 54.0])),
        np.full((2, 2), 1100.0),
        bounds_error=False,
        fill_value=1100.0,
    )
    l_in, s_in = np.array([750.0]), np.array([12000.0])
    lon_c, lat_c, h_c = forward_geolocate_radar_grid(meta, orbit, l_in, s_in, dem_interp, h_init_m=1100.0)
    ecefs = lonlat_height_to_ecef(lon_c, lat_c, h_c)
    t_az, r_m = solve_zero_doppler_ecef(ecefs, orbit, t_init_s=750.0 * meta.azimuth_time_interval_s)
    l_back = float(t_az[0, 0]) / meta.azimuth_time_interval_s
    s_back = ((2.0 * float(r_m[0, 0]) / SPEED_OF_LIGHT_MPS) - meta.slant_range_time_s) * meta.range_sampling_rate_hz
    assert abs(l_back - 750.0) < 0.01
    assert abs(s_back - 12000.0) < 0.01


def test_compute_tops_ramp_phase_positive_kt() -> None:
    meta = SimpleNamespace(
        lines=1500,
        samples=20000,
        azimuth_time_interval_s=0.002055556,
        slant_range_time_s=0.0058,
        range_sampling_rate_hz=64345238.0,
        wavelength_m=0.05546576,
        azimuth_steering_rate_deg_s=0.98,
        fm_t0_s=0.006,
        fm_coeffs=(-2200.0, 0.0, 0.0),
        dc_t0_s=0.006,
        dc_coeffs=(35.0, 0.0, 0.0),
    )
    lines = np.array([[749.0], [750.0]], dtype=np.float64)
    samples = np.array([[10000.0]], dtype=np.float64)
    ph = compute_tops_ramp_phase(meta, lines, samples, v_sat_mps=7594.0)
    # Second derivative d2(phi)/d(eta)^2 = 2 * pi * kt must be positive (~ +2*pi*1490)
    lines3 = np.array([[748.0], [749.0], [750.0]], dtype=np.float64)
    ph3 = compute_tops_ramp_phase(meta, lines3, samples, v_sat_mps=7594.0)
    kt_est = float(ph3[2, 0] - 2.0 * ph3[1, 0] + ph3[0, 0]) / (2.0 * np.pi * (meta.azimuth_time_interval_s**2))
    assert 1400.0 < kt_est < 1600.0
    assert np.isfinite(ph).all()


def test_real_slc_deramp_flattens_azimuth_chirp_if_cached() -> None:
    zips = sorted(Path("data/raw/sentinel1/pilot").glob("*.zip"))
    eofs = sorted(Path("data/raw/orbits").glob("*.EOF"))
    if not zips or not eofs:
        pytest.skip("Real pilot files not cached")

    meta = load_burst_meta(zips[0])
    orbit = load_orbit_eof(_find_matching_eof(eofs, meta.burst_start_utc), meta.burst_start_utc)
    v_sat = orbit_speed_at_mid_burst(meta, orbit)
    assert 7400.0 < v_sat < 7750.0

    slc = read_burst_slc(meta)
    l_grid = np.arange(meta.lines, dtype=np.float64)[:, None]
    s_grid = np.arange(meta.samples, dtype=np.float64)[None, :]
    ramp = compute_tops_ramp_phase(meta, l_grid, s_grid, v_sat_mps=v_sat)
    deramped = slc * np.exp(-1j * ramp).astype(np.complex64)

    c0 = max(meta.first_valid_sample + 500, meta.samples // 2 - 200)
    sub = deramped[meta.first_valid_line + 10 : meta.last_valid_line - 10, c0 : c0 + 400]
    med_dph = float(np.median(np.angle(np.sum(sub[1:] * np.conj(sub[:-1]), axis=1))))
    assert abs(med_dph) < 0.08
