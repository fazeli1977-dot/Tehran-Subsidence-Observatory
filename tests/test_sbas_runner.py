from __future__ import annotations

from datetime import UTC, datetime

from tso.insar.sbas_runner import _parse_iso


def test_parse_iso_handles_z_and_naive() -> None:
    dt_z = _parse_iso("2026-10-12T02:36:53Z")
    dt_n = _parse_iso("2026-10-12T02:36:53")
    assert dt_z.tzinfo == UTC
    assert dt_n == datetime(2026, 10, 12, 2, 36, 53, tzinfo=UTC)


import numpy as np

from tso.qc.metrics import phase_to_los_mm


def test_los_sign_convention_subsidence_is_negative() -> None:
    # With ifg = c1 * conj(c2), range increase (subsidence) produces positive unwrapped phase,
    # so geophysical LOS displacement uses sign=-1 (negative = subsidence).
    disp_mm = phase_to_los_mm(np.array([4.0 * np.pi], dtype=np.float32), sign=-1)
    assert float(disp_mm[0]) < -50.0
    assert np.isclose(float(disp_mm[0]), -55.465763, atol=1e-4)
