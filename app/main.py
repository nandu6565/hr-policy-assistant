"""Application entry point: build the FastAPI app and wire its parts together."""
import logging  # app startup/shutdown messages
from contextlib import asynccontextmanager  # turns lifespan() into a startup/shutdown handler

from fastapi import FastAPI  # the web application class

from app.api import register_error_handlers, router  # global Groq-error handler + all endpoints
from app.core import get_settings, setup_logging  # validated settings + log configuration
from app.rag import get_rag_pipeline  # warm-up: load model, open DB, create LLM client
from app.telemetry import setup_telemetry, shutdown_telemetry  # tracing startup and flush-on-shutdown
from app.telemetry.exclusions import is_noise  # predicate that skips tracing for docs, health and favicon requests

logger = logging.getLogger(__name__)  # logger named "app.main"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Code before `yield` runs at startup; code after it runs at shutdown."""
    settings = get_settings()  # fail fast: invalid .env stops the server immediately
    setup_logging(settings.log_level)
    setup_telemetry()  # tracing is configured before the first request can arrive
    logger.info("Starting %s | model=%s", app.title, settings.groq_model)

    # Warm-up: load the embedding model, open ChromaDB and create the Groq client NOW,
    # so the first user request isn't slowed down by a multi-second model load.
    get_rag_pipeline()
    logger.info("RAG pipeline ready")

    yield  # the app serves requests while suspended here

    logger.info("Shutting down")
    shutdown_telemetry()  # export the queued spans before the process exits


def create_app() -> FastAPI:
    """App factory: one place that assembles the application."""
    app = FastAPI(
        title="HR Policy Assistant",
        version="0.1.0",
        lifespan=lifespan,
        telemetry={"exclude": is_noise},  # other telemetry options keep their defaults; auto_configure stays False
    )
    register_error_handlers(app)  # Groq errors -> clean 429/502/503/504 responses
    app.include_router(router)  # /health, /chat, /search
    return app


# Module-level app object: what `uvicorn app.main:app` and the tests import.
app = create_app()