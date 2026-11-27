from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tso.insar.snap import SENTINEL1_C_WAVELENGTH_M


@dataclass(frozen=True)
class QualitySummary:
    total_pixels: int
    valid_pixels: int
    valid_fraction: float
    mean_coherence: float | None
    median_coherence: float | None
    p10_coherence: float | None
    p90_coherence: float | None
    min_coherence_threshold: float


def phase_to_los_mm(
    unwrapped_phase_rad: np.ndarray,
    wavelength_m: float = SENTINEL1_C_WAVELENGTH_M,
    sign: int = 1,
) -> np.ndarray:
    if sign not in (-1, 1):
        raise ValueError("sign must be +1 or -1")
    scale_mm = (wavelength_m / (4.0 * np.pi)) * 1000.0 * float(sign)
    return unwrapped_phase_rad.astype(np.float32) * np.float32(scale_mm)


def build_quality_mask(
    coherence: np.ndarray,
    unwrapped_phase: np.ndarray | None = None,
    layover_shadow: np.ndarray | None = None,
    min_coherence: float = 0.35,
) -> tuple[np.ndarray, QualitySummary]:
    coh = np.asarray(coherence, dtype=np.float32)
    valid = np.isfinite(coh) & (coh >= np.float32(min_coherence)) & (coh <= np.float32(1.0))

    if unwrapped_phase is not None:
        unw = np.asarray(unwrapped_phase, dtype=np.float32)
        valid &= np.isfinite(unw)

    if layover_shadow is not None:
        ls = np.asarray(layover_shadow)
        valid &= np.isfinite(ls) & (ls == 0)

    total = int(coh.size)
    valid_count = int(np.count_nonzero(valid))
    finite_coh = coh[np.isfinite(coh)]

    if finite_coh.size > 0:
        mean_c = float(np.mean(finite_coh))
        p10, med_c, p90 = [float(x) for x in np.percentile(finite_coh, [10, 50, 90])]
    else:
        mean_c = med_c = p10 = p90 = None

    summary = QualitySummary(
        total_pixels=total,
        valid_pixels=valid_count,
        valid_fraction=(valid_count / total) if total > 0 else 0.0,
        mean_coherence=mean_c,
        median_coherence=med_c,
        p10_coherence=p10,
        p90_coherence=p90,
        min_coherence_threshold=min_coherence,
    )
    return valid, summary