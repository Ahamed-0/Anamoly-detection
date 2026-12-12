"""FastAPI application entrypoint with lifecycle scheduler and middleware."""

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.anomalies import router as anomalies_router
from app.api.detect import router as detect_router
from app.api.feedback import router as feedback_router
from app.api.health import router as health_router
from app.api.ingest import router as ingest_router
from app.api.metrics import router as metrics_router
from app.api.simulate import router as simulate_router
from app.api.ui import root_redirect
from app.api.ui import router as ui_router
from app.config import Settings, get_settings
from app.logging_conf import configure_logging
from app.scheduler import create_scheduler

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        scheduler = None
        if cfg.scheduler_enabled:
            scheduler = create_scheduler(cfg)
            scheduler.start()
            logger.info("APScheduler started")
        try:
            yield
        finally:
            if scheduler is not None:
                scheduler.shutdown(wait=False)
                logger.info("APScheduler stopped")

    application = FastAPI(
        title=cfg.app_name,
        version="0.1.0",
        description="Time-Series Anomaly Platform with Explainable Alerts",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def enforce_request_size_limit(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        """Reject requests whose Content-Length exceeds configured maximum."""
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                size = int(content_length)
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"detail": "Invalid Content-Length header."},
                )
            if size > cfg.max_request_size_bytes:
                return JSONResponse(
                    status_code=413,
                    content={
                        "detail": (
                            f"Request body too large ({size} bytes). "
                            f"Max allowed is {cfg.max_request_size_bytes} bytes."
                        )
                    },
                )
        return await call_next(request)

    application.include_router(health_router)
    application.include_router(metrics_router)
    application.include_router(ingest_router)
    application.include_router(simulate_router)
    application.include_router(detect_router)
    application.include_router(anomalies_router)
    application.include_router(feedback_router)
    application.include_router(ui_router)
    application.add_api_route("/", root_redirect, methods=["GET"], include_in_schema=False)

    logger.info("FastAPI application initialized", extra={"app_env": cfg.app_env})
    return application


app = create_app()
