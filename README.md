# Tehran Subsidence Observatory

**Multi-Track Sentinel-1A/1D IW TOPS SBAS Land Subsidence Monitoring & 2D Decomposition Platform for Tehran Province**

This research and screening project is intended for geospatial researchers and environmental practitioners exploring ground deformation in Tehran Province. It provides InSAR processing estimates and a WebGIS viewer, not independently validated ground truth or site-specific engineering conclusions. See [CONTRIBUTING.md](CONTRIBUTING.md) to report issues or collaborate.

[![CI](https://github.com/fazeli1977-dot/Tehran-Subsidence-Observatory/actions/workflows/ci.yml/badge.svg)](https://github.com/fazeli1977-dot/Tehran-Subsidence-Observatory/actions/workflows/ci.yml)
[![Web Quality](https://github.com/fazeli1977-dot/Tehran-Subsidence-Observatory/actions/workflows/web.yml/badge.svg)](https://github.com/fazeli1977-dot/Tehran-Subsidence-Observatory/actions/workflows/web.yml)
[![Live Demo](https://img.shields.io/badge/Live_Demo-Cloudflare_Pages-F38020?logo=cloudflarepages&logoColor=white)](https://tehran-subsidence-observatory.pages.dev/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React + MapLibre](https://img.shields.io/badge/WebGIS-React_%2B_MapLibre_GL-61DAFB?logo=react&logoColor=black)](https://maplibre.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Live Public Observatory:** [tehran-subsidence-observatory.pages.dev](https://tehran-subsidence-observatory.pages.dev/)

## Overview

**Tehran Subsidence Observatory** is an end-to-end, reproducible InSAR processing and WebGIS platform monitoring active land subsidence across all **16 counties of Tehran Province** (`13,613.39 km2`, OCHA COD-AB `IR028`) using real **Sentinel-1A / Sentinel-1D IW TOPS SLC** acquisitions (`2026-04-03` to `2026-11-05`, spanning the operational S1A-to-S1D handoff) and `AUX_POEORB` precise orbits.

## Key Scientific Capabilities & Processing Outputs

- **Real Multi-Burst TOPS SBAS Engine:** 11 active bursts across 3 tracks (`D35`, `D137`, `A28`) merged onto a unified `0.001 deg (~100 m)` province grid.
- **2D Vertical & East-West Decomposition:** Combines Descending (`25.46%` province coverage, `16/16` counties) and Ascending (`16.16%` coverage, `8/16` counties) LOS rates with `1-sigma` uncertainty propagation (`min |det| >= 0.15`).
- **Curvature-Aware Asymmetric IRLS Detrending:** Separates localized alluvial subsidence bowls from regional orbital ramps and stratified tropospheric delay against `Copernicus GLO-30 DEM`.
- **Zero-Extrapolation Honesty:** Areas outside acquired burst footprints or below temporal coherence (`tcoh < 0.72`) are explicitly masked and reported as uncovered.
- **Peak Estimated Vertical Subsidence Rate (2026 SBAS Product):** `-364.0 mm/yr` (annualized InSAR/SBAS processing estimate over the 2026 observation window) in the Southwest Tehran Plain (`Islamshahr`: median `-101.6 mm/yr`, `Baharestan`: peak `-349.0 mm/yr`, `Shahriar`: peak `-335.0 mm/yr`, `Tehran County`: peak `-316.4 mm/yr`), referenced to assumed-stable Tehran urban bedrock (`~0 mm/yr`).
- **Infrastructure & Climate Context:** Screening-level intersection with `5,794` OpenStreetMap critical assets and `Open-Meteo` gridded precipitation/ET0 context.

## Screenshots

| Interactive Map & Point Time-Series Inspector | 16-County Zonal Statistics |
| :---: | :---: |
| ![Map and Point Inspector](docs/screenshots/01-map-inspector.png) | ![16 Counties Table](docs/screenshots/02-counties-table.png) |

| Critical Infrastructure Screening (OSM) | Meteorological Water-Balance Context |
| :---: | :---: |
| ![OSM Infrastructure Screening](docs/screenshots/03-osm-screening.png) | ![Climate Context](docs/screenshots/04-climate-context.png) |

## Architecture

- `src/tso/insar/` — Native TOPS coregistration, `SNAPHU` unwrapping, SBAS WLS inversion, curvature-IRLS detrending, multi-burst mosaicking, and 2D Asc/Desc decomposition.
- `src/tso/adapters/` — Cached adapters for Copernicus CDSE (`SLC` & `AUX_POEORB`), `Copernicus GLO-30 DEM`, OCHA boundaries, `Open-Meteo`, and `OSM Overpass`.
- `src/tso/api/` — `FastAPI` service with in-memory raster/JSON caching, point HDF5 time-series queries, metadata-tagged GeoTIFF export, and UTF-8 CSV export.
- `web/` — Bilingual (`English LTR / Persian RTL`) `React + TypeScript + MapLibre GL` frontend with dual build modes (`uvicorn` live API and static `Cloudflare Pages` bundle).
- `tests/` — `35` automated `pytest` checks covering pure scientific math, raster rendering, API routes, and OSM deduplication.

## Quickstart

    uv sync
    cd web && npm install && npm run build && cd ..
    uvicorn tso.api.app:app --host 127.0.0.1 --port 8000

## Scientific Disclaimer & Limitations

- **Processing Estimates vs. Ground Truth:** Reported deformation velocities are annualized InSAR/SBAS processing estimates on a `~100 m` grid derived from a limited 2026 observation window (`2026-04-03` to `2026-11-05`) and relative to a local urban bedrock reference assumption. They are subject to phase-unwrapping, tropospheric, and decomposition uncertainties (`1-sigma`) and have **not** been independently validated against GNSS or geodetic leveling benchmarks.
- **Spatial Coverage:** Only pixels within acquired burst footprints and meeting temporal coherence thresholds (`tcoh >= 0.72`) are reported; 2D decomposition is restricted to areas with both Ascending and Descending coverage.
- **Screening Scope:** All infrastructure intersections represent screening-level (`~100 m`) velocity overlays and do not substitute for site-specific geotechnical or structural engineering assessments. Meteorological summaries provide regional water-balance context only and do not measure piezometric groundwater levels.
