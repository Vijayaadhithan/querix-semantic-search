"""Internal dependency readiness checks with bounded response caching."""

from __future__ import annotations

from concurrent.futures import Future
from datetime import UTC, datetime
from typing import Any

import requests
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from core.settings import EMBED_MODEL, OLLAMA_BASE_URL


def _evaluate_readiness(application: FastAPI) -> tuple[dict[str, Any], int]:
    tenant_mode = bool(application.state.tenant_mode)
    registry = getattr(application.state, "tenant_registry", None)
    checks: dict[str, Any] = {}
    if tenant_mode:
        pool = application.state.tenant_service_pool
        checks.update(pool.readiness_checks())
    else:
        checks["legacy"] = application.state.search_service.readiness()

    if getattr(application.state, "redis_required", False):
        redis_cache = getattr(application.state, "redis_cache", None)
        checks["redis"] = {
            "ok": bool(redis_cache and redis_cache.ping(force=True)),
        }

    usage_store = getattr(application.state, "usage_store", None)
    if usage_store is not None:
        try:
            checks["usage_tracking"] = usage_store.readiness()
        except Exception as exc:
            checks["usage_tracking"] = {
                "ok": False,
                "error_type": type(exc).__name__,
            }

    ollama = _ollama_readiness(application)
    checks["ollama"] = ollama
    ready_now = all(check.get("ok", False) for check in checks.values())
    payload = {
        "status": "ok" if ready_now else "not_ready",
        "tenant_mode": tenant_mode,
        "configured_companies": (len(registry.profiles) if registry is not None else 1),
        "checked_at_utc": datetime.now(UTC).isoformat(),
        # Preserve these response fields for compatibility. Readiness
        # successes are never cached because routing must stop as soon as
        # a critical dependency fails.
        "cache_seconds": 0,
        "cached": False,
    }
    return payload, (200 if ready_now else 503)


def readiness_response(application: FastAPI) -> JSONResponse:
    """Return a fresh readiness result, coalescing only concurrent probes."""
    owner = False
    with application.state.readiness_cache_lock:
        inflight: Future | None = getattr(
            application.state, "_readiness_inflight", None
        )
        if inflight is None:
            inflight = Future()
            application.state._readiness_inflight = inflight
            owner = True
    if not owner:
        payload, status_code = inflight.result()
        return JSONResponse(dict(payload), status_code=status_code)
    try:
        result = _evaluate_readiness(application)
        inflight.set_result(result)
    except BaseException as exc:
        inflight.set_exception(exc)
        raise
    finally:
        with application.state.readiness_cache_lock:
            if getattr(application.state, "_readiness_inflight", None) is inflight:
                application.state._readiness_inflight = None
    payload, status_code = result
    return JSONResponse(payload, status_code=status_code)


def _ollama_readiness(application: FastAPI) -> dict[str, Any]:
    if not application.state.check_ollama_readiness:
        return {"ok": True, "checked": False}
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2)
        response.raise_for_status()
        names = {model.get("name") for model in response.json().get("models", [])}
        return {
            "ok": EMBED_MODEL in names,
            "checked": True,
            "model": EMBED_MODEL,
        }
    except Exception as exc:
        return {
            "ok": False,
            "checked": True,
            "model": EMBED_MODEL,
            "error_type": type(exc).__name__,
        }
