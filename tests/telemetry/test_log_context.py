"""TraceContextFilter: fields come from the active span, or "-" when there is none."""
import logging  # the record type the filter modifies
from opentelemetry import trace  # tracer used to open a real span in the test

from app.telemetry.log_context import TraceContextFilter  # the class under test


def _record() -> logging.LogRecord:
    """A minimal log record, enough for the filter to write onto."""
    return logging.LogRecord("test", logging.INFO, __file__, 1, "msg", None, None)


def test_outside_a_span_fields_are_dashes() -> None:
    record = _record()
    assert TraceContextFilter().filter(record) is True  # the filter keeps every record
    assert getattr(record, "trace_id") == "-"  # getattr: LogRecord's type stubs don't declare the fields the filter adds
    assert getattr(record, "span_id") == "-"


def test_inside_a_span_fields_match_the_span(span_exporter) -> None:  # span_exporter sets the global provider (conftest)
    tracer = trace.get_tracer("test")  # a tracer from the global provider
    record = _record()
    with tracer.start_as_current_span("demo") as span:  # open a real span
        TraceContextFilter().filter(record)  # filter runs while the span is current
        ctx = span.get_span_context()
    assert getattr(record, "trace_id") == format(ctx.trace_id, "032x")  # 32 hex characters
    assert getattr(record, "span_id") == format(ctx.span_id, "016x")  # 16 hex characters