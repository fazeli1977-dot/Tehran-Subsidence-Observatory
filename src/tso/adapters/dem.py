from __future__ import annotations

import math
from pathlib import Path

import httpx

from tso.metadata.provenance import InputSourceRecord, sha256_file, utc_now_iso


class CopernicusDemAdapter:
    def __init__(
        self,
        cache_dir: Path,
        cog_s3_base: str = "https://copernicus-dem-30m.s3.amazonaws.com",
        client: httpx.Client | None = None,
    ) -> None:
        self.cache_dir = cache_dir / "dem"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cog_s3_base = cog_s3_base.rstrip("/")
        self._client = client

    @staticmethod
    def tile_names_for_bbox(minx: float, miny: float, maxx: float, maxy: float) -> list[str]:
        tiles: list[str] = []
        lat_min = math.floor(miny)
        lat_max = math.floor(maxy)
        lon_min = math.floor(minx)
        lon_max = math.floor(maxx)
        for lat in range(lat_min, lat_max + 1):
            ns = "N" if lat >= 0 else "S"
            for lon in range(lon_min, lon_max + 1):
                ew = "E" if lon >= 0 else "W"
                tiles.append(f"Copernicus_DSM_COG_10_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM")
        return tiles

    def tile_url(self, tile_name: str) -> str:
        return f"{self.cog_s3_base}/{tile_name}/{tile_name}.tif"

    def ensure_tiles_for_bbox(
        self,
        bounds: tuple[float, float, float, float],
    ) -> list[InputSourceRecord]:
        tiles = self.tile_names_for_bbox(*bounds)
        records: list[InputSourceRecord] = []
        own_client = self._client is None
        client = self._client or httpx.Client(timeout=120.0, follow_redirects=True)
        try:
            for tile in tiles:
                url = self.tile_url(tile)
                local_tif = self.cache_dir / f"{tile}.tif"
                if local_tif.exists() and local_tif.stat().st_size > 0:
                    records.append(
                        InputSourceRecord(
                            source_name="Copernicus DEM GLO-30 COG",
                            url=url,
                            identifier=tile,
                            version="GLO-30",
                            fetched_at=utc_now_iso(),
                            license="COP-DEM-GLO-30 Full, Free & Open",
                            unit="meters (EGM2008 orthometric height)",
                            crs="EPSG:4326",
                            sha256=sha256_file(local_tif),
                            local_path=str(local_tif),
                            cache_hit=True,
                        )
                    )
                    continue

                tmp_tif = self.cache_dir / f"{tile}.tif.part"
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    with tmp_tif.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=65536):
                            fh.write(chunk)
                tmp_tif.replace(local_tif)
                records.append(
                    InputSourceRecord(
                        source_name="Copernicus DEM GLO-30 COG",
                        url=url,
                        identifier=tile,
                        version="GLO-30",
                        fetched_at=utc_now_iso(),
                        license="COP-DEM-GLO-30 Full, Free & Open",
                        unit="meters (EGM2008 orthometric height)",
                        crs="EPSG:4326",
                        sha256=sha256_file(local_tif),
                        local_path=str(local_tif),
                        cache_hit=False,
                    )
                )
        finally:
            if own_client:
                client.close()
        return records