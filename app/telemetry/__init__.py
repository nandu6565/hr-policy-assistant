"""Tracing: startup and shutdown driven by OTEL_* variables, plus trace context for log lines."""
from app.telemetry.setup import setup_telemetry, shutdown_telemetry  # the two calls the app makes

__all__ = ["setup_telemetry", "shutdown_telemetry"]  # the public names of this package