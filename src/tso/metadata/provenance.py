from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class InputSourceRecord(BaseModel):
    source_name: str
    url: str
    identifier: str
    version: str | None = None
    acquisition_date: str | None = None
    fetched_at: str = Field(default_factory=utc_now_iso)
    license: str
    unit: str | None = None
    crs: str | None = None
    sha256: str | None = None
    local_path: str | None = None
    cache_hit: bool = False
    notes: str | None = None


class OutputProductRecord(BaseModel):
    product_id: str
    product_type: str
    path: str
    unit: str
    crs: str
    bounds_wgs84: list[float] | None = None
    valid_pixel_fraction: float | None = None
    date_start: str | None = None
    date_end: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    sha256: str | None = None
    derived_from_ids: list[str] = Field(default_factory=list)
    notes: str | None = None


class RunManifest(BaseModel):
    run_id: str
    phase: str
    pipeline_version: str
    software_versions: dict[str, str] = Field(default_factory=dict)
    parameters: dict[str, Any] = Field(default_factory=dict)
    inputs: list[InputSourceRecord] = Field(default_factory=list)
    outputs: list[OutputProductRecord] = Field(default_factory=list)
    status: str = "running"
    errors: list[str] = Field(default_factory=list)
    started_at: str = Field(default_factory=utc_now_iso)
    completed_at: str | None = None


def save_manifest(manifest: RunManifest, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    tmp_path.replace(path)
    return path


def load_manifest(path: Path) -> RunManifest:
    return RunManifest.model_validate_json(path.read_text(encoding="utf-8"))