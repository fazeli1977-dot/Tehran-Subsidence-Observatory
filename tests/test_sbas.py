from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import h5py
import numpy as np
import pytest

from tso.insar.sbas import (
    ReferencePointInfo,
    build_sbas_network,
    compute_closure_stats,
    invert_sbas_wls,
    remove_orbital_ramp_and_topo,
    save_sbas_hdf5,
    select_reference_point,
)


def test_build_sbas_network_forms_connected_triangles() -> None:
    t0 = datetime(2026, 7, 1, tzinfo=UTC)
    dates = [t0 + timedelta(days=12 * i) for i in range(6)]
    pairs, triangles = build_sbas_network(dates, max_step=2, max_temporal_days=30.0)
    assert len(pairs) == 9  # 5 sequential + 4 skip-1
    assert len(triangles) == 4


def test_ramp_and_topo_removal_preserves_localized_subsidence() -> None:
    rows, cols = 120, 120
    yy, xx = np.mgrid[0:rows, 0:cols]
    elev = 1000.0 + 5.0 * yy
    ramp = 12.0 * (xx / cols) - 8.0 * (yy / rows) + 0.02 * (elev - 1000.0)
    # Localized subsidence bowl (-25 mm)
    bowl = -25.0 * np.exp(-(((xx - 60) ** 2 + (yy - 60) ** 2) / (2 * 8.0**2)))
    field = (ramp + bowl).astype(np.float32)
    coh = np.full((rows, cols), 0.85, dtype=np.float32)

    corr, _ = remove_orbital_ramp_and_topo(field, coh, elevation_m=elev)
    assert abs(float(np.median(corr[:15, :15]))) < 1.0
    assert float(corr[60, 60]) == pytest.approx(-25.0, abs=1.5)


def test_sbas_inversion_closure_and_hdf5(tmp_path: Path) -> None:
    t0 = datetime(2026, 7, 1, tzinfo=UTC)
    dates = [t0 + timedelta(days=12 * i) for i in range(6)]
    pairs, triangles = build_sbas_network(dates, max_step=2, max_temporal_days=30.0)

    rows, cols = 16, 16
    t_yr = np.array([(d - t0).total_seconds() / (86400.0 * 365.25) for d in dates])
    true_rate = np.full((rows, cols), -120.0, dtype=np.float64)
    true_rate[0:4, 0:4] = 0.0  # stable reference corner

    disp_stack = np.zeros((len(pairs), rows, cols), dtype=np.float32)
    for idx, p in enumerate(pairs):
        disp_stack[idx] = true_rate * (t_yr[p.idx2] - t_yr[p.idx1])

    coh_stack = np.full_like(disp_stack, 0.85)
    # Reference relative to stable corner
    ref = select_reference_point(disp_stack, coh_stack)
    assert isinstance(ref, ReferencePointInfo)
    disp_ref = disp_stack - disp_stack[:, 1:2, 1:2]

    phase_stack = disp_ref * (4.0 * np.pi / 55.465763)
    cl = compute_closure_stats(phase_stack, triangles)
    assert cl.triangle_count == 4
    assert cl.rms_closure_rad is not None and cl.rms_closure_rad < 1e-4

    res = invert_sbas_wls(disp_ref, coh_stack, pairs, dates)
    assert float(res["velocity_mm_yr"][10, 10]) == pytest.approx(-120.0, abs=0.5)
    assert float(res["temporal_coherence"][10, 10]) > 0.99

    h5_file = save_sbas_hdf5(
        tmp_path / "timeseries.h5",
        [d.isoformat() for d in dates],
        res["timeseries_mm"],
        res["velocity_mm_yr"],
        res["velocity_std_mm_yr"],
        res["temporal_coherence"],
        [50.7, 35.3, 51.7, 35.7],
        ref,
    )
    with h5py.File(h5_file, "r") as f:
        assert f["timeseries_mm"].shape == (6, rows, cols)
        assert f["velocity_mm_yr"].shape == (rows, cols)


def test_common_mask_detrend_preserves_closure_and_bowl() -> None:
    from datetime import UTC, datetime, timedelta

    from tso.insar.sbas import (
        build_sbas_network,
        compute_closure_stats,
        invert_sbas_wls,
        remove_stack_ramp_and_topo_common,
    )

    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    dts = [t0 + timedelta(days=12 * k) for k in range(5)]
    pairs, triangles = build_sbas_network(dts, max_step=2, max_temporal_days=30.0)

    h, w = 48, 48
    yy, xx = np.mgrid[0:h, 0:w]
    bowl = -180.0 * np.exp(-(((xx - 34) ** 2 + (yy - 14) ** 2) / (2.0 * 4.5**2)))
    elev = 1000.0 + 200.0 * ((yy - 24) / 24.0)

    raw_stack = np.zeros((len(pairs), h, w), dtype=np.float32)
    coh_stack = np.full((len(pairs), h, w), 0.92, dtype=np.float32)
    rng = np.random.default_rng(7)
    for idx, p in enumerate(pairs):
        dt_yr = p.dt_days / 365.25
        ramp = rng.normal(0.0, 6.0) * (xx - 24) / 24.0 + rng.normal(0.0, 3.0) * (elev - 1000.0) / 200.0
        raw_stack[idx] = (bowl * dt_yr + ramp).astype(np.float32)

    det_stack, bg_n = remove_stack_ramp_and_topo_common(
        raw_stack, coh_stack, pairs, dts, elevation_m=elev, bg_vel_tol_mm_yr=5.0
    )
    assert bg_n > 1000
    phase_stack = det_stack * np.float32(-4.0 * np.pi / 55.465763)
    cl = compute_closure_stats(phase_stack, triangles)
    assert cl.rms_closure_rad is not None and cl.rms_closure_rad < 1e-4

    inv = invert_sbas_wls(det_stack, coh_stack, pairs, dts)
    rel_bowl = float(inv["velocity_mm_yr"][14, 34] - inv["velocity_mm_yr"][44, 4])
    assert abs(rel_bowl - (-180.0)) < 5.0


def test_stack_detrend_survives_half_burst_subsidence_bowl() -> None:
    from datetime import UTC, datetime, timedelta

    from tso.insar.sbas import build_sbas_network, remove_stack_ramp_and_topo_common

    rows, cols = 60, 60
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, rows), np.linspace(-1.0, 1.0, cols), indexing="ij")
    elev = 1000.0 + 800.0 * np.clip(0.5 - yy, 0.0, 1.0) + 400.0 * np.cos(3.0 * xx)
    # 50% of burst (south half, yy > 0) is a deep -200 mm/yr subsidence bowl
    true_vel = -200.0 * np.exp(-(((yy - 0.55) / 0.32) ** 2 + (xx / 0.45) ** 2))
    dates = [datetime(2026, 6, 1, tzinfo=UTC) + timedelta(days=24 * i) for i in range(6)]
    pairs, _ = build_sbas_network(dates, max_step=2, max_temporal_days=60.0)

    raw = np.empty((len(pairs), rows, cols), dtype=np.float32)
    coh = np.full((len(pairs), rows, cols), 0.90, dtype=np.float32)
    for k, sp in enumerate(pairs):
        dt_yr = sp.dt_days / 365.25
        ramp = (60.0 * xx - 80.0 * yy + 0.03 * (elev - 1100.0)) * dt_yr
        raw[k] = (true_vel * dt_yr + ramp).astype(np.float32)

    det, bg_n = remove_stack_ramp_and_topo_common(raw, coh, pairs, dates, elevation_m=elev)
    assert bg_n > 600
    # North stable half (yy < -0.5) must stay flat near 0 (< 3 mm/yr), not tilted!
    dt0 = pairs[0].dt_days / 365.25
    v_est_north = float(np.mean(det[0, :15, :] / dt0))
    assert abs(v_est_north) < 3.0
    v_est_bowl = float(np.min(det[0] / dt0))
    assert abs(v_est_bowl - np.min(true_vel)) < 8.0

