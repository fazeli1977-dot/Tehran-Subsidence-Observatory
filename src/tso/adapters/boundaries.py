from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import httpx

from tso.metadata.provenance import InputSourceRecord, sha256_file, utc_now_iso

HDX_COD_AB_PACKAGE_API = "https://data.humdata.org/api/3/action/package_show?id=cod-ab-irn"


class BoundaryAdapter:
    def __init__(self, cache_dir: Path, client: httpx.Client | None = None) -> None:
        self.cache_dir = cache_dir / "boundaries"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._client = client

    def ensure_tehran_boundaries(
        self,
        province_pcode: str = "IR028",
        force_refresh: bool = False,
    ) -> tuple[Path, Path, InputSourceRecord]:
        prov_out = self.cache_dir / f"tehran_province_{province_pcode.lower()}.geojson"
        counties_out = self.cache_dir / f"tehran_counties_{province_pcode.lower()}.geojson"
        prov_meta = self.cache_dir / f"boundary_provenance_{province_pcode.lower()}.json"

        if not force_refresh and prov_out.exists() and counties_out.exists() and prov_meta.exists():
            rec = InputSourceRecord.model_validate_json(prov_meta.read_text(encoding="utf-8"))
            rec.cache_hit = True
            return prov_out, counties_out, rec

        own_client = self._client is None
        client = self._client or httpx.Client(timeout=90.0, follow_redirects=True)
        try:
            pkg_resp = client.get(HDX_COD_AB_PACKAGE_API)
            pkg_resp.raise_for_status()
            pkg = pkg_resp.json()["result"]
            gj_res = next(
                r for r in pkg["resources"]
                if "geojson" in str(r.get("format", "")).lower()
                or str(r.get("name", "")).lower().endswith("geojson.zip")
            )
            dl_url = gj_res["download_url"]
            zip_resp = client.get(dl_url)
            zip_resp.raise_for_status()
            zip_bytes = zip_resp.content
        finally:
            if own_client:
                client.close()

        zip_path = self.cache_dir / "irn_admin_boundaries.geojson.zip"
        zip_path.write_bytes(zip_bytes)

        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            adm1: dict[str, Any] = json.loads(zf.read("irn_admin1.geojson").decode("utf-8"))
            adm2: dict[str, Any] = json.loads(zf.read("irn_admin2.geojson").decode("utf-8"))

        prov_feats = [f for f in adm1["features"] if f["properties"].get("adm1_pcode") == province_pcode]
        county_feats = [f for f in adm2["features"] if f["properties"].get("adm1_pcode") == province_pcode]
        if len(prov_feats) != 1 or len(county_feats) < 1:
            raise ValueError(f"Invalid boundary extraction for {province_pcode}: adm1={len(prov_feats)}, adm2={len(county_feats)}")

        prov_out.write_text(
            json.dumps({"type": "FeatureCollection", "features": prov_feats}, ensure_ascii=False),
            encoding="utf-8",
        )
        counties_out.write_text(
            json.dumps({"type": "FeatureCollection", "features": county_feats}, ensure_ascii=False),
            encoding="utf-8",
        )

        rec = InputSourceRecord(
            source_name="OCHA HDX COD-AB Iran",
            url=dl_url,
            identifier=f"cod-ab-irn:{province_pcode}",
            version="v01",
            acquisition_date=str(prov_feats[0]["properties"].get("valid_on")),
            fetched_at=utc_now_iso(),
            license="CC BY-IGO (http://creativecommons.org/licenses/by/3.0/igo/legalcode)",
            unit="degrees (EPSG:4326)",
            crs="EPSG:4326",
            sha256=sha256_file(zip_path),
            local_path=str(prov_out),
            cache_hit=False,
            notes=f"Extracted 1 province and {len(county_feats)} counties for {province_pcode}",
        )
        prov_meta.write_text(rec.model_dump_json(indent=2), encoding="utf-8")
        return prov_out, counties_out, rec