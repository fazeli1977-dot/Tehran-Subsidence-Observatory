from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np


@dataclass(frozen=True)
class SbasPairSpec:
    idx1: int
    idx2: int
    date1: str
    date2: str
    dt_days: float


@dataclass(frozen=True)
class ReferencePointInfo:
    row: int
    col: int
    lon: float | None
    lat: float | None
    mean_coherence: float
    temporal_std_mm: float
    rationale: str


@dataclass(frozen=True)
class ClosureTriangleStats:
    triangle_count: int
    rms_closure_rad: float | None
    median_abs_closure_rad: float | None
    fraction_within_half_cycle: float | None


def build_sbas_network(
    acq_datetimes: list[datetime],
    max_step: int = 2,
    max_temporal_days: float = 36.0,
) -> tuple[list[SbasPairSpec], list[tuple[int, int, int]]]:
    """Build connected sequential + skip SBAS pairs and list all closed triangles (p_ij, p_jk, p_ik)."""
    n = len(acq_datetimes)
    if n < 3:
        raise ValueError("Need at least 3 acquisitions for a connected SBAS closure network")

    pairs: list[SbasPairSpec] = []
    pair_lookup: dict[tuple[int, int], int] = {}

    for i in range(n - 1):
        for step in range(1, max_step + 1):
            j = i + step
            if j >= n:
                continue
            dt_days = (acq_datetimes[j] - acq_datetimes[i]).total_seconds() / 86400.0
            if dt_days <= 0 or (step > 1 and dt_days > max_temporal_days):
                continue
            pair_lookup[(i, j)] = len(pairs)
            pairs.append(
                SbasPairSpec(
                    idx1=i,
                    idx2=j,
                    date1=acq_datetimes[i].strftime("%Y%m%d"),
                    date2=acq_datetimes[j].strftime("%Y%m%d"),
                    dt_days=dt_days,
                )
            )

    triangles: list[tuple[int, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) not in pair_lookup:
                continue
            for k in range(j + 1, n):
                if (j, k) in pair_lookup and (i, k) in pair_lookup:
                    triangles.append((pair_lookup[(i, j)], pair_lookup[(j, k)], pair_lookup[(i, k)]))

    return pairs, triangles


def remove_orbital_ramp_and_topo(
    phase_or_disp: np.ndarray,
    coherence: np.ndarray,
    elevation_m: np.ndarray | None = None,
    min_coh: float = 0.45,
    n_irls: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit and remove weighted bilinear spatial ramp + stratified elevation-correlated delay."""
    rows, cols = phase_or_disp.shape
    yy, xx = np.mgrid[0:rows, 0:cols]
    x_norm = (xx - 0.5 * cols) / max(1.0, 0.5 * cols)
    y_norm = (yy - 0.5 * rows) / max(1.0, 0.5 * rows)

    valid = np.isfinite(phase_or_disp) & np.isfinite(coherence) & (coherence >= min_coh)
    if elevation_m is not None:
        valid &= np.isfinite(elevation_m)
        h_valid = elevation_m[valid]
        h_mean = float(np.mean(h_valid)) if h_valid.size > 0 else 0.0
        h_std = float(np.std(h_valid)) if h_valid.size > 0 else 1.0
        h_norm = (elevation_m - h_mean) / max(h_std, 1.0)
    else:
        h_norm = None

    if int(np.count_nonzero(valid)) < 50:
        return phase_or_disp.copy(), np.zeros(4, dtype=np.float64)

    yv, xv = y_norm[valid], x_norm[valid]
    val_v = phase_or_disp[valid].astype(np.float64)
    w_base = np.clip(coherence[valid].astype(np.float64), 0.05, 1.0) ** 2

    if h_norm is not None:
        hv = h_norm[valid]
        A_v = np.column_stack([xv, yv, hv, np.ones_like(xv)])
    else:
        A_v = np.column_stack([xv, yv, np.ones_like(xv)])

    w = w_base.copy()
    beta = np.zeros(A_v.shape[1], dtype=np.float64)
    for _ in range(n_irls):
        Aw = A_v * w[:, None]
        bw = val_v * w
        beta, _, _, _ = np.linalg.lstsq(Aw, bw, rcond=None)
        res = val_v - A_v @ beta
        mad = float(np.median(np.abs(res))) * 1.4826
        scale = max(mad, 1e-3)
        huber = np.where(np.abs(res) <= 1.5 * scale, 1.0, (1.5 * scale) / np.abs(res))
        w = w_base * huber

    if h_norm is not None:
        model = beta[0] * x_norm + beta[1] * y_norm + beta[2] * h_norm + beta[3]
        coeffs_out = beta
    else:
        model = beta[0] * x_norm + beta[1] * y_norm + beta[2]
        coeffs_out = np.array([beta[0], beta[1], 0.0, beta[2]], dtype=np.float64)

    corrected = np.where(np.isfinite(phase_or_disp), phase_or_disp - model, np.nan).astype(np.float32)
    return corrected, coeffs_out


def remove_stack_ramp_and_topo_common(
    raw_disp_stack: np.ndarray,
    coh_stack: np.ndarray,
    pairs: list[SbasPairSpec],
    acq_datetimes: list[datetime],
    elevation_m: np.ndarray | None = None,
    slope_deg: np.ndarray | None = None,
    min_coh: float = 0.50,
    bg_vel_tol_mm_yr: float = 15.0,
) -> tuple[np.ndarray, int]:
    """Remove a shared weighted ramp + topo phase from all pairs over stable non-deforming ground.

    Separates localized subsidence bowls from planar/elevation ramps by detecting low-curvature
    (small Laplacian of coarse velocity) stable plateau domains first, then refining via
    asymmetric IRLS so subsidence up to half the burst does not tilt the fitted plane.
    """
    import warnings

    from scipy.ndimage import uniform_filter

    m, rows, cols = raw_disp_stack.shape
    t_years = np.array([(dt - acq_datetimes[0]).total_seconds() / (365.25 * 86400.0) for dt in acq_datetimes], dtype=np.float64)
    dt_pairs = np.array([max(t_years[p.idx2] - t_years[p.idx1], 1e-4) for p in pairs], dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_coh = np.nanmean(coh_stack, axis=0)
    all_fin = np.all(np.isfinite(raw_disp_stack), axis=0) & np.isfinite(mean_coh)
    if elevation_m is not None:
        all_fin &= np.isfinite(elevation_m)
    slope_ok = np.ones((rows, cols), dtype=bool) if slope_deg is None else (np.isfinite(slope_deg) & (slope_deg <= 18.0))
    cand = all_fin & slope_ok & (mean_coh >= min_coh)

    if int(np.sum(cand)) < 40:
        return raw_disp_stack.copy(), 0

    num = np.zeros((rows, cols), dtype=np.float64)
    den = float(np.sum(dt_pairs**2))
    for k in range(m):
        num += dt_pairs[k] * np.where(all_fin, raw_disp_stack[k].astype(np.float64), 0.0)
    v0 = np.where(all_fin, num / max(den, 1e-9), np.nan)

    # Local deviation from wide smoothed trend highlights curved subsidence bowls vs linear ramps
    v_fill = np.where(all_fin, v0, float(np.nanmedian(v0)))
    k_win = max(5, min(rows, cols) // 5)
    # Laplacian/curvature-like local residual from a linear plane: positive/flat outside bowl center, strongly negative inside bowl
    lap_v = v_fill - uniform_filter(v_fill, size=k_win, mode="nearest")

    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, rows), np.linspace(-1.0, 1.0, cols), indexing="ij")
    if elevation_m is not None:
        h_fin = elevation_m[cand]
        h_mean = float(np.mean(h_fin))
        h_std = max(float(np.std(h_fin)), 1.0)
        h_norm = (elevation_m.astype(np.float64) - h_mean) / h_std
        cols_full = [np.ones(rows * cols), xx.ravel(), yy.ravel(), h_norm.ravel()]
    else:
        cols_full = [np.ones(rows * cols), xx.ravel(), yy.ravel()]
    G_full = np.column_stack(cols_full)

    idx_cand = np.flatnonzero(cand.ravel())
    G_c = G_full[idx_cand]
    v_c = v0.ravel()[idx_cand].astype(np.float64)
    w_coh = np.clip(mean_coh.ravel()[idx_cand].astype(np.float64), 0.1, 1.0)
    lap_c = lap_v.ravel()[idx_cand]

    # Emphasize low-curvature non-bowl regions initially (exclude negative bowl trough where lap_c < -2)
    curv_thr = np.percentile(lap_c, 35.0)
    w_rob = np.where(lap_c >= max(-1.5, curv_thr), 1.0, 0.05)
    reg = np.diag([0.0] + [1e-4] * (G_c.shape[1] - 1))

    res = np.zeros_like(v_c)
    for it in range(10):
        w_eff = w_coh * w_rob
        Gw = G_c * w_eff[:, None]
        beta_v = np.linalg.solve(Gw.T @ G_c + reg, Gw.T @ v_c)
        raw_res = v_c - (G_c @ beta_v)
        stable_subset = raw_res[w_rob > 0.4] if np.sum(w_rob > 0.4) >= 30 else raw_res
        anchor = float(np.median(stable_subset))
        res = raw_res - anchor
        w_neg = np.where(res < -4.0, 1.0 / (1.0 + ((-4.0 - res) / 3.0) ** 4), 1.0)
        w_pos = np.where(res > 20.0, 1.0 / (1.0 + ((res - 20.0) / 8.0) ** 2), 1.0)
        w_rob = np.clip(w_neg * w_pos, 1e-4, 1.0)

    bg_in = np.abs(res) <= max(bg_vel_tol_mm_yr, 12.0)
    idx_bg = idx_cand[bg_in] if int(np.sum(bg_in)) >= 30 else idx_cand
    bg_count = int(idx_bg.size)
    if bg_count < 30:
        return raw_disp_stack.copy(), 0

    G_bg = G_full[idx_bg]
    w_bg = np.sqrt(np.clip(mean_coh.ravel()[idx_bg], 0.1, 1.0))
    Gw_bg = G_bg * w_bg[:, None]
    lhs_bg = Gw_bg.T @ Gw_bg + reg

    out_stack = raw_disp_stack.copy()
    for k in range(m):
        y_k = raw_disp_stack[k].ravel()[idx_bg].astype(np.float64)
        beta_k = np.linalg.solve(lhs_bg, Gw_bg.T @ (y_k * w_bg))
        ramp_k = (G_full @ beta_k).reshape(rows, cols)
        out_stack[k] = np.where(np.isfinite(raw_disp_stack[k]), raw_disp_stack[k] - ramp_k, np.nan).astype(np.float32)

    return out_stack, bg_count


def select_reference_point(
    pair_disp_stack: np.ndarray,
    pair_coh_stack: np.ndarray,
    lon_grid: np.ndarray | None = None,
    lat_grid: np.ndarray | None = None,
    slope_deg: np.ndarray | None = None,
    min_mean_coh: float = 0.65,
    max_slope_deg: float = 10.0,
) -> ReferencePointInfo:
    """Select an objectively stable, high-coherence reference pixel present across all pairs."""
    all_valid = np.all(np.isfinite(pair_disp_stack) & np.isfinite(pair_coh_stack), axis=0)
    mean_coh = np.where(all_valid, np.mean(pair_coh_stack, axis=0), 0.0)
    std_disp = np.where(all_valid, np.std(pair_disp_stack, axis=0), np.inf)

    cand = all_valid & (mean_coh >= min_mean_coh)
    if slope_deg is not None:
        cand &= np.isfinite(slope_deg) & (slope_deg <= max_slope_deg)

    if not np.any(cand):
        # Relax coherence threshold systematically if scene is sparse, never fabricate
        cand = all_valid & (mean_coh >= 0.45)
        if slope_deg is not None:
            cand &= np.isfinite(slope_deg) & (slope_deg <= 20.0)
    if not np.any(cand):
        cand = all_valid

    if not np.any(cand):
        raise RuntimeError("No pixel is valid across all SBAS interferograms for reference selection")

    # Rank candidates by high coherence and low dispersion across pairs
    med_std = float(np.median(std_disp[cand])) + 1e-3
    score = np.where(cand, mean_coh - 0.15 * (std_disp / med_std), -np.inf)
    r, c = [int(x) for x in np.unravel_index(int(np.argmax(score)), score.shape)]

    lon_val = float(lon_grid[r, c]) if lon_grid is not None else None
    lat_val = float(lat_grid[r, c]) if lat_grid is not None else None
    return ReferencePointInfo(
        row=r,
        col=c,
        lon=lon_val,
        lat=lat_val,
        mean_coherence=float(mean_coh[r, c]),
        temporal_std_mm=float(std_disp[r, c]),
        rationale=(
            f"Auto-selected pixel (row={r}, col={c}) valid across 100% of pairs with "
            f"mean_coh={float(mean_coh[r, c]):.3f} and low inter-pair dispersion ({float(std_disp[r, c]):.2f} mm)"
        ),
    )


def compute_closure_stats(
    pair_phase_stack: np.ndarray,
    triangles: list[tuple[int, int, int]],
    min_abs_coh_mask: np.ndarray | None = None,
) -> ClosureTriangleStats:
    if not triangles:
        return ClosureTriangleStats(0, None, None, None)

    closures: list[np.ndarray] = []
    for p_ij, p_jk, p_ik in triangles:
        c = pair_phase_stack[p_ij] + pair_phase_stack[p_jk] - pair_phase_stack[p_ik]
        mask = np.isfinite(c)
        if min_abs_coh_mask is not None:
            mask &= min_abs_coh_mask
        if np.any(mask):
            closures.append(np.abs(c[mask]))

    if not closures:
        return ClosureTriangleStats(len(triangles), None, None, None)

    all_abs = np.concatenate(closures)
    return ClosureTriangleStats(
        triangle_count=len(triangles),
        rms_closure_rad=float(np.sqrt(np.mean(all_abs**2))),
        median_abs_closure_rad=float(np.median(all_abs)),
        fraction_within_half_cycle=float(np.mean(all_abs <= np.pi)),
    )


def invert_sbas_wls(
    pair_disp_mm: np.ndarray,
    pair_coh: np.ndarray,
    pairs: list[SbasPairSpec],
    acq_datetimes: list[datetime],
    min_pair_coh: float = 0.25,
    min_valid_pair_frac: float = 0.70,
) -> dict[str, np.ndarray]:
    """Invert SBAS interferogram stack per pixel via weighted least squares (relative to first epoch=0)."""
    m_pairs, rows, cols = pair_disp_mm.shape
    n_dates = len(acq_datetimes)
    n_unknowns = n_dates - 1

    # Design matrix B: phi_pair(i, j) = d(j) - d(i), with d(0) = 0
    B = np.zeros((m_pairs, n_unknowns), dtype=np.float64)
    for p_idx, spec in enumerate(pairs):
        if spec.idx1 > 0:
            B[p_idx, spec.idx1 - 1] = -1.0
        if spec.idx2 > 0:
            B[p_idx, spec.idx2 - 1] = 1.0

    t_years = np.array(
        [(dt - acq_datetimes[0]).total_seconds() / (86400.0 * 365.25) for dt in acq_datetimes],
        dtype=np.float64,
    )

    ts_mm = np.full((n_dates, rows, cols), np.nan, dtype=np.float32)
    vel_mm_yr = np.full((rows, cols), np.nan, dtype=np.float32)
    vel_std_mm_yr = np.full((rows, cols), np.nan, dtype=np.float32)
    temp_coh = np.full((rows, cols), np.nan, dtype=np.float32)

    valid_obs = np.isfinite(pair_disp_mm) & np.isfinite(pair_coh) & (pair_coh >= min_pair_coh)
    min_pairs_needed = max(n_unknowns, int(np.ceil(m_pairs * min_valid_pair_frac)))
    n_obs_px = np.sum(valid_obs, axis=0)

    # Fast path for pixels where ALL pairs are valid (single vectorized matrix solve)
    full_mask = n_obs_px == m_pairs
    if np.any(full_mask):
        y_full = pair_disp_mm[:, full_mask].astype(np.float64)  # (M, P)
        w_full = np.clip(pair_coh[:, full_mask].astype(np.float64), 0.1, 1.0) ** 2
        # Per-pixel WLS via (B^T W B)^-1 B^T W y
        # BtW: (P, U, M) = B.T[None, :, :] * w_full.T[:, None, :]
        BtW = B.T[None, :, :] * w_full.T[:, None, :]  # (P, U, M)
        BtWB = np.einsum("pum,mv->puv", BtW, B) + 1e-9 * np.eye(n_unknowns)[None, :, :]
        BtWy = np.einsum("pum,mp->pu", BtW, y_full)
        sol_full = np.linalg.solve(BtWB, BtWy[..., None])[..., 0]  # (P, U)

        ts_full = np.concatenate([np.zeros((sol_full.shape[0], 1)), sol_full], axis=1)  # (P, N)
        ts_mm[:, full_mask] = ts_full.T.astype(np.float32)

        # Residual temporal coherence
        pred = B @ sol_full.T  # (M, P)
        res_rad = (y_full - pred) * (4.0 * np.pi / 55.465763)
        tc_full = np.abs(np.mean(np.exp(1j * res_rad), axis=0))
        temp_coh[full_mask] = tc_full.astype(np.float32)

        # Linear trend + standard error on time series
        t_mean = np.mean(t_years)
        dt_t = t_years - t_mean
        denom_t = float(np.sum(dt_t**2))
        y_mean = np.mean(ts_full, axis=1, keepdims=True)
        slope = np.sum((ts_full - y_mean) * dt_t[None, :], axis=1) / denom_t
        fit = y_mean + slope[:, None] * dt_t[None, :]
        dof = max(1, n_dates - 2)
        s2 = np.sum((ts_full - fit) ** 2, axis=1) / dof
        se = np.sqrt(np.maximum(s2, 0.0) / denom_t)
        vel_mm_yr[full_mask] = slope.astype(np.float32)
        vel_std_mm_yr[full_mask] = se.astype(np.float32)

    # Partial pixels: connected subset with >= min_pairs_needed valid pairs
    partial_coords = np.argwhere((~full_mask) & (n_obs_px >= min_pairs_needed))
    t_mean = np.mean(t_years)
    dt_t = t_years - t_mean
    denom_t = float(np.sum(dt_t**2))
    dof = max(1, n_dates - 2)

    for r, c in partial_coords:
        vm = valid_obs[:, r, c]
        Bp = B[vm, :]
        if np.linalg.matrix_rank(Bp) < n_unknowns:
            continue
        yp = pair_disp_mm[vm, r, c].astype(np.float64)
        wp = np.clip(pair_coh[vm, r, c].astype(np.float64), 0.1, 1.0) ** 2
        Aw = Bp * wp[:, None]
        BtWB = Bp.T @ Aw + 1e-9 * np.eye(n_unknowns)
        sol = np.linalg.solve(BtWB, Aw.T @ yp)
        ts_px = np.concatenate([[0.0], sol])
        ts_mm[:, r, c] = ts_px.astype(np.float32)

        res_rad = (yp - Bp @ sol) * (4.0 * np.pi / 55.465763)
        temp_coh[r, c] = float(np.abs(np.mean(np.exp(1j * res_rad))))

        slope = float(np.sum((ts_px - np.mean(ts_px)) * dt_t) / denom_t)
        fit = np.mean(ts_px) + slope * dt_t
        s2 = float(np.sum((ts_px - fit) ** 2) / dof)
        vel_mm_yr[r, c] = np.float32(slope)
        vel_std_mm_yr[r, c] = np.float32(np.sqrt(max(s2, 0.0) / denom_t))

    return {
        "timeseries_mm": ts_mm,
        "velocity_mm_yr": vel_mm_yr,
        "velocity_std_mm_yr": vel_std_mm_yr,
        "temporal_coherence": temp_coh,
        "t_years": t_years,
    }


def save_sbas_hdf5(
    h5_path: Path,
    dates_iso: list[str],
    timeseries_mm: np.ndarray,
    velocity_mm_yr: np.ndarray,
    velocity_std_mm_yr: np.ndarray,
    temporal_coherence: np.ndarray,
    bounds_wgs84: list[float],
    ref_info: ReferencePointInfo,
) -> Path:
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5_path, "w") as f:
        f.attrs["crs"] = "EPSG:4326"
        f.attrs["bounds_wgs84"] = np.asarray(bounds_wgs84, dtype=np.float64)
        f.attrs["unit_displacement"] = "mm (LOS; negative=away/subsidence)"
        f.attrs["unit_velocity"] = "mm/yr (LOS; negative=away/subsidence)"
        f.attrs["reference_row"] = ref_info.row
        f.attrs["reference_col"] = ref_info.col
        if ref_info.lon is not None:
            f.attrs["reference_lon"] = ref_info.lon
        if ref_info.lat is not None:
            f.attrs["reference_lat"] = ref_info.lat

        dt_ascii = [d.encode("utf-8") for d in dates_iso]
        f.create_dataset("dates", data=np.array(dt_ascii, dtype="S32"))
        f.create_dataset("timeseries_mm", data=timeseries_mm.astype(np.float32), compression="gzip", compression_opts=4)
        f.create_dataset("velocity_mm_yr", data=velocity_mm_yr.astype(np.float32), compression="gzip", compression_opts=4)
        f.create_dataset("velocity_std_mm_yr", data=velocity_std_mm_yr.astype(np.float32), compression="gzip", compression_opts=4)
        f.create_dataset("temporal_coherence", data=temporal_coherence.astype(np.float32), compression="gzip", compression_opts=4)
    return h5_path
