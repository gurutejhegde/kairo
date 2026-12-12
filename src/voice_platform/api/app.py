"""FastAPI application factory with model lifespan warmup and static demo serving."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from voice_platform import __version__
from voice_platform.api.routes_openai import router as openai_router
from voice_platform.api.routes_system import router as system_router
from voice_platform.api.routes_voices import router as voices_router
from voice_platform.api.routes_ws import router as ws_router
from voice_platform.config import PlatformConfig, load_config
from voice_platform.logging_utils import configure_logging
from voice_platform.session.manager import PlatformRuntime

logger = logging.getLogger(__name__)


def create_app(
    cfg: PlatformConfig | None = None,
    preload_models: bool = True,
) -> FastAPI:
    """Build and configure the FastAPI voice platform server."""
    cfg = cfg or load_config()
    configure_logging(level=cfg.service.log_level, log_format=cfg.service.log_format)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        runtime = PlatformRuntime(cfg)
        app.state.runtime = runtime
        if preload_models:
            try:
                runtime.preload()
            except Exception as exc:
                logger.warning("Preload warning (models may load lazily or need download): %s", exc)
        yield
        for sess in list(runtime.sessions.values()):
            await sess.close()

    app = FastAPI(
        title="Local Voice Intelligence Platform",
        version=__version__,
        description="Local-first modular STT, TTS, VAD, Smart Turn, and streaming voice API.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(system_router)
    app.include_router(openai_router)
    app.include_router(voices_router)
    app.include_router(ws_router)

    demo_html = Path(cfg.project_root) / "demo" / "web" / "index.html"

    @app.get("/demo", include_in_schema=False)
    async def serve_demo():
        if demo_html.exists():
            return FileResponse(demo_html)
        return {"message": "Demo UI not found"}

    return app
