from __future__ import annotations

import time
import urllib.parse
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from tso.metadata.provenance import InputSourceRecord, sha256_file, utc_now_iso


@dataclass
class BurstItem:
    id: str
    name: str
    burst_id: int
    absolute_burst_id: int | None
    swath: str
    orbit_direction: str
    relative_orbit: int
    polarization: str
    platform: str
    start_time: str
    end_time: str
    parent_product_id: str
    parent_product_name: str
    geo_footprint: dict[str, Any]


def normalize_odata_next_link(next_link: str, odata_base: str) -> str:
    parsed_next = urllib.parse.urlparse(next_link)
    parsed_base = urllib.parse.urlparse(odata_base)
    return urllib.parse.urlunparse((
        parsed_base.scheme,
        parsed_base.netloc,
        parsed_next.path,
        "",
        parsed_next.query,
        "",
    ))


class CDSEAdapter:
    def __init__(
        self,
        odata_base: str = "https://catalogue.dataspace.copernicus.eu/odata/v1",
        token_url: str = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token",
        client: httpx.Client | None = None,
    ) -> None:
        self.odata_base = odata_base.rstrip("/")
        self.token_url = token_url
        self._external_client = client
        self._token: str | None = None
        self._token_expiry: float = 0.0

    def _get_client(self) -> httpx.Client:
        return self._external_client or httpx.Client(timeout=120.0)

    def fetch_access_token(self, username: str | None, password: str | None) -> str:
        if not username or not password:
            raise ValueError(
                "CDSE credentials are missing. Copy .env.example to .env and set CDSE_USERNAME and CDSE_PASSWORD."
            )
        if self._token and time.time() < self._token_expiry - 60:
            return self._token

        own_client = self._external_client is None
        client = self._get_client()
        try:
            resp = client.post(
                self.token_url,
                data={
                    "client_id": "cdse-public",
                    "grant_type": "password",
                    "username": username,
                    "password": password,
                },
            )
            resp.raise_for_status()
            payload = resp.json()
            self._token = payload["access_token"]
            self._token_expiry = time.time() + float(payload.get("expires_in", 600))
            return self._token
        finally:
            if own_client:
                client.close()

    def _odata_get_all(self, endpoint: str, filter_expr: str, expand: str | None = None, top: int = 1000) -> list[dict[str, Any]]:
        params: dict[str, str] = {
            "$filter": filter_expr,
            "$orderby": "ContentDate/Start asc",
            "$top": str(top),
        }
        if expand:
            params["$expand"] = expand
        url: str | None = f"{self.odata_base}/{endpoint}?" + urllib.parse.urlencode(
            params, quote_via=urllib.parse.quote
        )
        own_client = self._external_client is None
        client = self._get_client()
        results: list[dict[str, Any]] = []
        try:
            while url:
                resp = client.get(url)
                resp.raise_for_status()
                body = resp.json()
                results.extend(body.get("value", []))
                nxt = body.get("@odata.nextLink")
                url = normalize_odata_next_link(nxt, self.odata_base) if nxt else None
            return results
        finally:
            if own_client:
                client.close()

    def search_bursts(
        self,
        burst_id: int,
        swath: str,
        orbit_direction: str,
        relative_orbit: int,
        polarization: str,
        start_iso: str,
        end_iso: str,
    ) -> list[BurstItem]:
        flt = (
            f"OperationalMode eq 'IW' "
            f"and ParentProductType eq 'IW_SLC__1S' "
            f"and BurstId eq {burst_id} "
            f"and SwathIdentifier eq '{swath}' "
            f"and OrbitDirection eq '{orbit_direction}' "
            f"and RelativeOrbitNumber eq {relative_orbit} "
            f"and PolarisationChannels eq '{polarization}' "
            f"and ContentDate/Start ge {start_iso} "
            f"and ContentDate/Start lt {end_iso}"
        )
        raw_items = self._odata_get_all("Bursts", flt)
        return [
            BurstItem(
                id=item["Id"],
                name=item["Name"],
                burst_id=int(item["BurstId"]),
                absolute_burst_id=item.get("AbsoluteBurstId"),
                swath=item["SwathIdentifier"],
                orbit_direction=item["OrbitDirection"],
                relative_orbit=int(item["RelativeOrbitNumber"]),
                polarization=item["PolarisationChannels"],
                platform=f"S1{item.get('PlatformSerialIdentifier', '?')}",
                start_time=item["ContentDate"]["Start"],
                end_time=item["ContentDate"]["End"],
                parent_product_id=item["ParentProductId"],
                parent_product_name=item["ParentProductName"],
                geo_footprint=item["GeoFootprint"],
            )
            for item in raw_items
        ]

    def find_orbit_file(self, platform: str, acq_start_iso: str, orbit_type: str = "AUX_POEORB") -> dict[str, Any] | None:
        flt = (
            "Collection/Name eq 'SENTINEL-1' "
            f"and contains(Name,'{platform}_OPER_{orbit_type}') "
            f"and ContentDate/Start le {acq_start_iso} "
            f"and ContentDate/End ge {acq_start_iso}"
        )
        items = self._odata_get_all("Products", flt, top=20)
        return items[-1] if items else None

    def download_burst_zip(
        self,
        burst: BurstItem,
        output_dir: Path,
        username: str | None,
        password: str | None,
        max_retries: int = 3,
    ) -> InputSourceRecord:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_zip = output_dir / f"{burst.name}.zip"
        burst_url = f"{self.odata_base}/Bursts({burst.id})/$value"

        if out_zip.exists() and out_zip.stat().st_size > 0 and zipfile.is_zipfile(out_zip):
            return InputSourceRecord(
                source_name="CDSE Sentinel-1 SLC Burst",
                url=burst_url,
                identifier=burst.id,
                version=burst.parent_product_name,
                acquisition_date=burst.start_time,
                fetched_at=utc_now_iso(),
                license="Legal notice on the use of Copernicus Sentinel Data and Service Information",
                unit="complex SLC",
                crs="Radar geometry (WGS84 orbit annotated)",
                sha256=sha256_file(out_zip),
                local_path=str(out_zip),
                cache_hit=True,
                notes=f"BurstId={burst.burst_id}, Swath={burst.swath}, RelOrbit={burst.relative_orbit}",
            )

        token = self.fetch_access_token(username, password)
        tmp_zip = output_dir / f"{burst.name}.zip.part"

        own_client = self._external_client is None
        client = self._external_client or httpx.Client(timeout=httpx.Timeout(30.0, read=600.0), follow_redirects=False)
        max_attempts = max(max_retries, 6)
        try:
            for attempt in range(1, max_attempts + 1):
                try:
                    headers = {"Authorization": f"Bearer {token}"}
                    with client.stream("POST", burst_url, headers=headers) as resp:
                        if resp.status_code in (429, 502, 503, 504):
                            ra = resp.headers.get("Retry-After")
                            wait_s = float(ra) if ra and ra.isdigit() else min(60.0, 5.0 * attempt)
                            time.sleep(wait_s)
                            raise RuntimeError(f"HTTP {resp.status_code} rate-limited on burst endpoint")
                        if 300 <= resp.status_code < 400:
                            redirect_url = resp.headers["Location"]
                            method = "GET" if resp.status_code == 303 else "POST"
                            with client.stream(method, redirect_url, headers=headers) as dl_resp:
                                if dl_resp.status_code in (429, 502, 503, 504):
                                    ra = dl_resp.headers.get("Retry-After")
                                    wait_s = float(ra) if ra and ra.isdigit() else min(60.0, 5.0 * attempt)
                                    time.sleep(wait_s)
                                    raise RuntimeError(f"HTTP {dl_resp.status_code} rate-limited on download endpoint")
                                if dl_resp.status_code == 405 and method == "POST":
                                    with client.stream("GET", redirect_url, headers=headers) as dl_get:
                                        dl_get.raise_for_status()
                                        with tmp_zip.open("wb") as fh:
                                            for chunk in dl_get.iter_bytes(chunk_size=65536):
                                                fh.write(chunk)
                                else:
                                    dl_resp.raise_for_status()
                                    with tmp_zip.open("wb") as fh:
                                        for chunk in dl_resp.iter_bytes(chunk_size=65536):
                                            fh.write(chunk)
                        else:
                            resp.raise_for_status()
                            with tmp_zip.open("wb") as fh:
                                for chunk in resp.iter_bytes(chunk_size=65536):
                                    fh.write(chunk)

                    if not zipfile.is_zipfile(tmp_zip):
                        raise ValueError(f"Downloaded burst is not a valid zip archive: {tmp_zip}")
                    tmp_zip.replace(out_zip)
                    break
                except Exception:
                    if tmp_zip.exists():
                        tmp_zip.unlink()
                    if attempt == max_attempts:
                        raise
                    time.sleep(min(30.0, 3.0 * attempt))
        finally:
            if own_client:
                client.close()

        return InputSourceRecord(
            source_name="CDSE Sentinel-1 SLC Burst",
            url=burst_url,
            identifier=burst.id,
            version=burst.parent_product_name,
            acquisition_date=burst.start_time,
            fetched_at=utc_now_iso(),
            license="Legal notice on the use of Copernicus Sentinel Data and Service Information",
            unit="complex SLC",
            crs="Radar geometry (WGS84 orbit annotated)",
            sha256=sha256_file(out_zip),
            local_path=str(out_zip),
            cache_hit=False,
            notes=f"BurstId={burst.burst_id}, Swath={burst.swath}, RelOrbit={burst.relative_orbit}",
        )