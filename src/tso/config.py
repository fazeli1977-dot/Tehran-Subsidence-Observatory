from __future__ import annotations

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class ProjectConfig(BaseModel):
    name: str
    name_fa: str
    pipeline_version: str
    target_start_year: int


class AoiConfig(BaseModel):
    province_name: str
    province_pcode: str
    boundary_source: str
    boundary_version: str
    boundary_license: str
    boundary_package_url: str


class PilotConfig(BaseModel):
    orbit_direction: str
    relative_orbit: int
    swath_identifier: str
    burst_id: int
    polarization: str
    acquisition_count_target: int
    max_temporal_baseline_days: int


class ProvinceConfig(BaseModel):
    out_pixel_deg: float = 0.001
    n_rg_looks: int = 20
    n_az_looks: int = 5
    max_temporal_days: float = 60.0
    max_step: int = 2
    min_tie_coherence: float = 0.70
    min_pair_coherence_unw: float = 0.25
    slope_mask_deg: float = 35.0
    workers: int = 4
    cleanup_heavy_intermediates: bool = True
    prune_raw_zips_after_burst: bool = True


class CdseSourceConfig(BaseModel):
    odata_base: str
    token_url: str
    bursts_extract_url: str
    license: str


class DemSourceConfig(BaseModel):
    cog_s3_base: str
    resolution_m: int
    license: str


class SourcesConfig(BaseModel):
    cdse: CdseSourceConfig
    copernicus_dem: DemSourceConfig


class QcThresholdsConfig(BaseModel):
    min_pair_coherence_unw: float
    min_mean_coherence_valid: float
    layover_shadow_mask_enabled: bool
    max_perpendicular_baseline_m: float
    reference_min_coherence: float


class PathsConfig(BaseModel):
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    cache_dir: Path
    logs_dir: Path


class CredentialsConfig(BaseModel):
    cdse_username: str | None = None
    cdse_password: str | None = None
    snap_gpt_path: str | None = None


class Settings(BaseModel):
    project_root: Path
    project: ProjectConfig
    aoi: AoiConfig
    pilot: PilotConfig
    province: ProvinceConfig = Field(default_factory=ProvinceConfig)
    sources: SourcesConfig
    qc_thresholds: QcThresholdsConfig
    paths: PathsConfig
    credentials: CredentialsConfig

    def resolve_path(self, rel_or_abs: Path) -> Path:
        return rel_or_abs if rel_or_abs.is_absolute() else (self.project_root / rel_or_abs).resolve()


def find_project_root(start: Path | None = None) -> Path:
    cur = (start or Path.cwd()).resolve()
    for candidate in [cur, *cur.parents]:
        if (candidate / "config" / "settings.yaml").exists():
            return candidate
    raise FileNotFoundError("Could not locate config/settings.yaml in current or parent directories")


def load_settings(project_root: Path | None = None) -> Settings:
    root = find_project_root(project_root)
    env_file = root / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)

    raw_yaml = yaml.safe_load((root / "config" / "settings.yaml").read_text(encoding="utf-8"))
    creds = CredentialsConfig(
        cdse_username=os.getenv("CDSE_USERNAME") or None,
        cdse_password=os.getenv("CDSE_PASSWORD") or None,
        snap_gpt_path=os.getenv("SNAP_GPT_PATH") or None,
    )
    return Settings(project_root=root, credentials=creds, **raw_yaml)