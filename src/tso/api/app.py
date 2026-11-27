from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles

from tso.api.raster_service import ObservatoryStore
from tso.api.routes import router as api_router


def create_app(project_root: Path | None = None) -> FastAPI:
    root = project_root or Path(__file__).resolve().parents[3]
    app = FastAPI(
        title="Tehran Subsidence Observatory API",
        version="1.0.0",
        description="Public scientific spatial API for Tehran Province Sentinel-1 InSAR subsidence monitoring.",
    )
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET"],
        allow_headers=["*"],
    )
    app.state.store = ObservatoryStore(root)
    app.include_router(api_router)

    dist_dir = root / "web" / "dist"
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="frontend")

    return app


app = create_app()
