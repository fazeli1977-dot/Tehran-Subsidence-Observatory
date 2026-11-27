from __future__ import annotations

from pathlib import Path

from rio_cogeo.cogeo import cog_translate, cog_validate
from rio_cogeo.profiles import cog_profiles


def write_cog(
    src_tif: Path,
    dst_cog: Path,
    overview_resampling: str = "average",
    compress_level: int = 6,
) -> tuple[Path, bool]:
    dst_cog.parent.mkdir(parents=True, exist_ok=True)
    profile = cog_profiles.get("deflate")
    profile.update({"zlevel": compress_level})
    cog_translate(
        str(src_tif),
        str(dst_cog),
        profile,
        overview_resampling=overview_resampling,
        quiet=True,
    )
    is_valid, _, _ = cog_validate(str(dst_cog), strict=True, quiet=True)
    return dst_cog, bool(is_valid)