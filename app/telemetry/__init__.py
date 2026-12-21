"""Tracing: spans for each request and each RAG stage, exported to the chosen destination."""
from app.telemetry.setup import setup_telemetry  # the one call that configures tracing at startup

__all__ = ["setup_telemetry"]  # the only public name in this package