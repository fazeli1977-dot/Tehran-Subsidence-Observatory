# Tehran Subsidence Observatory

Bilingual (Persian RTL / English LTR) geospatial web observatory monitoring land subsidence across Tehran Province (OCHA IR028, 16 counties) using ESA Copernicus Sentinel-1A & Sentinel-1D IW TOPS interferometry (2026-04-03 to 2026-11-05).

## Key Findings (2D Vertical Peak Subsidence)
- Islamshahr: median -101.6 mm/yr, peak -364.0 mm/yr
- Baharestan: median -33.9 mm/yr, peak -349.0 mm/yr
- Shahriar: median -37.6 mm/yr, peak -335.0 mm/yr
- Tehran SW Urban Bowl: stable reference +0.7 mm/yr, peak -316.4 mm/yr

Negative velocity = subsidence. Areas outside acquired bursts or with tcoh < 0.72 are reported transparently as uncovered (zero extrapolation).

## Quickstart
Run FastAPI + built frontend: .venv/Scripts/python.exe -m uvicorn tso.api.app:app --host 127.0.0.1 --port 8000
Then open http://127.0.0.1:8000 in a browser.
Run checks: ruff check src tests && pytest -v

## Attributions
Copernicus Sentinel-1 (CDSE), Copernicus GLO-30 DEM, OCHA HDX IR028, OpenStreetMap Overpass (screening only), Open-Meteo ERA5 (climate context only).
