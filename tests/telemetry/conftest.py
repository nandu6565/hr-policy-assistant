"""Shared tracing setup for tests: one in-memory span exporter for the whole test session."""
import pytest  # fixtures
from opentelemetry import trace  # global API that the code under test uses
from opentelemetry.sdk.trace import TracerProvider  # the provider that the spans go through
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # export each span right away, so tests see it immediately
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # keeps finished spans in a list


@pytest.fixture(scope="session")
def span_exporter() -> InMemorySpanExporter:
    """One exporter for the session. The global provider can only be set once, so it is set here."""
    exporter = InMemorySpanExporter()  # collects spans in memory
    provider = TracerProvider()  # no resource needed for tests
    provider.add_span_processor(SimpleSpanProcessor(exporter))  # no batching delay in tests
    trace.set_tracer_provider(provider)  # OpenTelemetry warns if this is called twice, so it runs once
    return exporter


@pytest.fixture
def spans(span_exporter: InMemorySpanExporter) -> InMemorySpanExporter:
    """Empty the exporter before each test, so spans from one test never leak into another."""
    span_exporter.clear()  # drop spans from earlier tests
    return span_exporter