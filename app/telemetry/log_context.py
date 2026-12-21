"""Trace context for logs: adds the current trace_id and span_id to every log record."""
import logging  # the Filter base class and the record type

from opentelemetry import trace  # reads the span that is current in this thread or task


class TraceContextFilter(logging.Filter):
    """Copies the active trace and span IDs onto each record, so a log line can be matched to its trace."""

    def filter(self, record: logging.LogRecord) -> bool:
        ctx = trace.get_current_span().get_span_context()  # the active span's identifiers
        record.trace_id = format(ctx.trace_id, "032x") if ctx.is_valid else "-"  # 32 hex characters, or a dash outside a request
        record.span_id = format(ctx.span_id, "016x") if ctx.is_valid else "-"  # 16 hex characters, or a dash
        return True  # keep every record; this filter only adds fields