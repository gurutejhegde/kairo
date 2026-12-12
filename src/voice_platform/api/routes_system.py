"""Health, status, and runtime metrics endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

router = APIRouter(prefix="/v1", tags=["system"])


@router.get("/health")
async def health(request: Request) -> dict[str, object]:
    runtime = request.app.state.runtime
    return {
        "status": "ok",
        "api_version": runtime.cfg.service.api_version,
        "active_sessions": runtime.metrics.active_sessions,
    }


@router.get("/status")
async def status(request: Request) -> dict[str, object]:
    runtime = request.app.state.runtime
    return runtime.status_snapshot()


@router.get("/metrics")
async def metrics(request: Request) -> dict[str, object]:
    runtime = request.app.state.runtime
    return runtime.metrics.snapshot()
