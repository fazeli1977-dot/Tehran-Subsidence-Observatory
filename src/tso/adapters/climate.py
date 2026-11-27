from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

STATION_META: list[dict[str, Any]] = [
    {
        "station_id": "tehran_plain_center",
        "name_en": "Tehran Central Urban Reference",
        "name_fa": "مرکز تهران (ایستگاه مرجع)",
        "lat": 35.6892,
        "lon": 51.3890,
    },
    {
        "station_id": "sw_subsidence_plain",
        "name_en": "SW Tehran Plain (Islamshahr-Baharestan)",
        "name_fa": "دشت جنوب‌غرب تهران (اسلامشهر-بهارستان)",
        "lat": 35.5522,
        "lon": 51.2364,
    },
]


def load_or_fetch_tehran_climate(
    cache_path: Path,
    start_date: str = "2025-01-01",
    end_date: str = "2026-11-20",
    refresh: bool = False,
) -> dict[str, Any]:
    """Load cached Open-Meteo ERA5/archive meteorological context for Tehran Plain."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if refresh or not cache_path.exists():
        params = {
            "latitude": [s["lat"] for s in STATION_META],
            "longitude": [s["lon"] for s in STATION_META],
            "start_date": start_date,
            "end_date": end_date,
            "daily": "precipitation_sum,et0_fao_evapotranspiration,temperature_2m_mean",
            "timezone": "Asia/Tehran",
        }
        r = httpx.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=30.0)
        r.raise_for_status()
        cache_path.write_text(json.dumps(r.json(), ensure_ascii=False), encoding="utf-8", newline="\n")

    raw = json.loads(cache_path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else [raw]

    stations_out: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        meta = STATION_META[idx] if idx < len(STATION_META) else {
            "station_id": f"station_{idx}",
            "name_en": f"Grid Point {idx + 1}",
            "name_fa": f"نقطه شبکه {idx + 1}",
            "lat": float(item.get("latitude", 0.0)),
            "lon": float(item.get("longitude", 0.0)),
        }
        daily = item.get("daily", {})
        dates = daily.get("time", [])
        precip = daily.get("precipitation_sum", [])
        et0 = daily.get("et0_fao_evapotranspiration", [])
        temp = daily.get("temperature_2m_mean", [])

        monthly: dict[str, dict[str, Any]] = defaultdict(lambda: {"precip": 0.0, "et0": 0.0, "temps": []})
        insar_window_precip = 0.0
        for dt_s, p, e, t in zip(dates, precip, et0, temp):
            ym = str(dt_s)[:7]
            if p is not None:
                monthly[ym]["precip"] += float(p)
                if "2026-04-01" <= str(dt_s) <= "2026-11-20":
                    insar_window_precip += float(p)
            if e is not None:
                monthly[ym]["et0"] += float(e)
            if t is not None:
                monthly[ym]["temps"].append(float(t))

        monthly_rows = []
        for ym in sorted(monthly):
            rec = monthly[ym]
            p_sum = round(rec["precip"], 1)
            e_sum = round(rec["et0"], 1)
            t_avg = round(sum(rec["temps"]) / len(rec["temps"]), 1) if rec["temps"] else None
            monthly_rows.append(
                {
                    "month": ym,
                    "precipitation_mm": p_sum,
                    "et0_mm": e_sum,
                    "water_balance_mm": round(p_sum - e_sum, 1),
                    "temp_mean_c": t_avg,
                }
            )

        valid_p = [float(x) for x in precip if x is not None]
        stations_out.append(
            {
                **meta,
                "start_date": dates[0] if dates else start_date,
                "end_date": dates[-1] if dates else end_date,
                "days_count": len(dates),
                "total_precip_mm": round(sum(valid_p), 1),
                "insar_window_precip_mm": round(insar_window_precip, 1),
                "monthly": monthly_rows,
            }
        )

    return {
        "source": "Open-Meteo Historical Weather Archive (ERA5 / IFS)",
        "disclaimer_en": "Gridded meteorological water-balance context only; does NOT measure groundwater piezometric head.",
        "disclaimer_fa": "فقط زمینه اقلیمی و بیلان بارش/تبخیر-تعرق شبکه‌ای است و جایگزین داده‌های پیزومتریک سطح آب زیرزمینی نیست.",
        "stations": stations_out,
    }
