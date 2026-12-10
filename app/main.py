"""Application entry point: build the FastAPI app and wire its parts together."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import register_error_handlers, router
from app.core import get_settings, setup_logging

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()                        # fail fast if .env is invalid
    setup_logging(settings.log_level)
    logger.info("Starting %s | model=%s", app.title, settings.groq_model)
    yield
    logger.info("Shutting down")


def create_app() -> FastAPI:
    """App factory: one place that assembles the application."""
    app = FastAPI(title="HR Policy Assistant", version="0.1.0", lifespan=lifespan)
    register_error_handlers(app)
    app.include_router(router)
    return app


app = create_app()                                   # uvicorn app.main:app