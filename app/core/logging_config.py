"""Logging setup, called once at application startup."""
import logging  # standard logging: loggers, handlers, formatters, filters
import sys  # stdout, the stream the console handler writes to

from app.telemetry.log_context import TraceContextFilter  # adds trace_id and span_id to every record

# trace/span fields come from TraceContextFilter; outside a request they show as "-"
LOG_FORMAT = (
    "%(asctime)s | %(levelname)-7s | %(name)s | "
    "trace=%(trace_id)s span=%(span_id)s | %(message)s"
)


def setup_logging(level: str = "INFO") -> None:
    """Configure root logging with a handler that stamps trace context on every record."""
    handler = logging.StreamHandler(sys.stdout)  # console output, same as basicConfig's default
    handler.setFormatter(logging.Formatter(LOG_FORMAT))  # the format now reads trace_id and span_id
    handler.addFilter(TraceContextFilter())  # filter on the handler, so records from child loggers get the fields too
    # basicConfig is a no-op if the root logger already has handlers, same as before
    logging.basicConfig(level=level, handlers=[handler])