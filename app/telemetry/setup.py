"""Configure OpenTelemetry once per process: which exporter receives spans and how the service is named."""
import logging  # log that tracing is on, and which exporter it uses

from opentelemetry import trace  # global API: the tracer provider is registered here
from opentelemetry.sdk.resources import Resource  # attributes attached to every span, such as the service name
from opentelemetry.sdk.trace import TracerProvider  # creates tracers and holds the span processors
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter  # batch spans, then print them

from app.core.config import Settings  # typed settings: exporter choice, service name, on/off switch

logger = logging.getLogger(__name__)  # logger named "app.telemetry.setup"
_configured = False  # guards against registering a second provider in the same process


def setup_telemetry(settings: Settings) -> None:
    """Register the tracer provider with the chosen exporter. Calling it again does nothing."""
    global _configured  # module-level flag, changed below
    if _configured or not settings.otel_enabled:  # already set up, or switched off in settings
        return

    provider = TracerProvider(
        resource=Resource.create({"service.name": settings.otel_service_name}),  # name attached to every span
    )
    if settings.otel_exporter == "console":  # print spans to stdout; useful in development
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))  # batch first, then export
    # "none": no processor is added, so spans are created but go nowhere.

    trace.set_tracer_provider(provider)  # make this the global provider that every get_tracer call uses
    _configured = True
    logger.info("Telemetry | exporter=%s service=%s", settings.otel_exporter, settings.otel_service_name)