"""OpenTelemetry setup driven by the standard OTEL_* environment variables, the way production services configure it."""
import logging  # log which exporter and sampler are active
import os  # read the standard OTEL_* variables from the environment

from opentelemetry import trace  # global API: the provider is registered here
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter  # sends spans to the collector over HTTP
from opentelemetry.sdk.resources import Resource  # identity attributes attached to every span
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider  # span processor base type and the provider, both public here
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter  # export pipeline pieces
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF, ALWAYS_ON, ParentBased, Sampler, TraceIdRatioBased  # sampling strategies

logger = logging.getLogger(__name__)  # logger named "app.telemetry.setup"
DEFAULT_SERVICE_NAME = "hr-policy-assistant"  # used only when OTEL_SERVICE_NAME is not set
_provider: TracerProvider | None = None  # kept so shutdown can flush it


def _resource() -> Resource:
    """The service's identity. The SDK already reads OTEL_SERVICE_NAME and OTEL_RESOURCE_ATTRIBUTES itself."""
    attributes: dict[str, str] = {}
    if "OTEL_SERVICE_NAME" not in os.environ:  # fill in a name only when the environment doesn't set one
        attributes["service.name"] = DEFAULT_SERVICE_NAME
    return Resource.create(attributes)


def _sampler() -> Sampler:
    """Pick the sampler named by OTEL_TRACES_SAMPLER. The default keeps every trace unless a parent says otherwise."""
    name = os.environ.get("OTEL_TRACES_SAMPLER", "parentbased_always_on")  # spec default
    ratio = float(os.environ.get("OTEL_TRACES_SAMPLER_ARG", "1.0"))  # fraction of traces kept by the ratio samplers
    if name == "always_on":
        return ALWAYS_ON
    if name == "always_off":
        return ALWAYS_OFF
    if name == "traceidratio":
        return TraceIdRatioBased(ratio)
    if name == "parentbased_traceidratio":  # production common choice: sample a fraction, follow the caller's decision
        return ParentBased(TraceIdRatioBased(ratio))
    if name == "parentbased_always_on":
        return ParentBased(ALWAYS_ON)
    raise ValueError(f"Unknown OTEL_TRACES_SAMPLER: {name!r}")  # fail at startup, not silently in production


def _span_processor() -> SpanProcessor | None:
    """Pick the exporter named by OTEL_TRACES_EXPORTER. None means spans are created but not exported."""
    name = os.environ.get("OTEL_TRACES_EXPORTER", "otlp")  # spec default: send to an OTLP collector
    if name == "otlp":
        # No endpoint argument: the exporter reads OTEL_EXPORTER_OTLP_ENDPOINT itself.
        return BatchSpanProcessor(OTLPSpanExporter())
    if name == "console":
        return BatchSpanProcessor(ConsoleSpanExporter())
    if name == "none":
        return None
    raise ValueError(f"Unknown OTEL_TRACES_EXPORTER: {name!r}")


def setup_telemetry() -> None:
    """Register the global tracer provider. Calling it twice does nothing."""
    global _provider  # module-level handle, kept for shutdown
    if _provider is not None:  # already set up in this process
        return
    if os.environ.get("OTEL_SDK_DISABLED", "false").lower() == "true":  # spec switch that turns the SDK off
        logger.info("Telemetry | disabled by OTEL_SDK_DISABLED")
        return
    provider = TracerProvider(resource=_resource(), sampler=_sampler())  # identity and sampling in one place
    processor = _span_processor()
    if processor is not None:
        provider.add_span_processor(processor)
    trace.set_tracer_provider(provider)  # every get_tracer call now uses this provider
    _provider = provider
    logger.info(
        "Telemetry | exporter=%s sampler=%s",
        os.environ.get("OTEL_TRACES_EXPORTER", "otlp"),
        os.environ.get("OTEL_TRACES_SAMPLER", "parentbased_always_on"),
    )


def shutdown_telemetry() -> None:
    """Export spans still in the queue, then stop. Called on app shutdown, so a restart doesn't drop the last spans."""
    global _provider
    if _provider is None:  # never set up, or already shut down
        return
    _provider.shutdown()  # flushes every batch processor before returning
    _provider = None