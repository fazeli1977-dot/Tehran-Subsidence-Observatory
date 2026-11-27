# Scientific Methodology & QC Protocol

1. Sensor Handoff: Sentinel-1A (Apr-May 2026) + Sentinel-1D (Jun-Nov 2026), wavelength 0.055465763 m, 11 QC-passed bursts (9 Desc D35/D137, 2 Asc A28).
2. Processing: Exact Copernicus state-vector radar geolocation on GLO-30 DEM, 20x5 multilooking (0.001 deg ~ 100 m), Goldstein filtering, SNAPHU MCF unwrapping (coh >= 0.25, slope <= 35 deg).
3. SBAS & Detrending: Short-baseline pairs (<= 60 days, max_step=2), loop-closure audit, curvature-aware asymmetric IRLS 4-param ramp+elevation detrending.
4. Harmonization & 2D Decomposition: WLS burst-overlap datum tying, stable-bedrock anchoring near 0 mm/yr, exact 2x2 WLS Vertical & East-West inversion with 1-sigma std propagation.
