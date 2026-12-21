"""Telemetry configuration from OTEL_* variables: identity, sampler choice, exporter choice, and the disable switch."""
import pytest  # fixtures and assertions about raised errors
from opentelemetry.sdk.trace.export import BatchSpanProcessor  # processor type the OTLP branch returns
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased  # sampler types we check for

import app.telemetry.setup as telemetry_setup  # module under test; NOT named setup_module, which pytest treats as a setup hook

OTEL_VARIABLES = [  # every variable these tests might set, removed before each test
    "OTEL_SERVICE_NAME",
    "OTEL_RESOURCE_ATTRIBUTES",
    "OTEL_TRACES_SAMPLER",
    "OTEL_TRACES_SAMPLER_ARG",
    "OTEL_TRACES_EXPORTER",
    "OTEL_SDK_DISABLED",
]


@pytest.fixture
def clean_env(monkeypatch):
    """Start every test with no OTEL_* variables set, so only what a test sets is in effect."""
    for name in OTEL_VARIABLES:
        monkeypatch.delenv(name, raising=False)  # raising=False: no error if the variable was not set
    return monkeypatch


def test_default_service_name_is_used_when_env_is_unset(clean_env) -> None:
    assert telemetry_setup._resource().attributes["service.name"] == "hr-policy-assistant"


def test_service_name_from_env_wins(clean_env) -> None:
    clean_env.setenv("OTEL_SERVICE_NAME", "service-from-env")
    # Resource.create() reads OTEL_SERVICE_NAME itself, so the env value is the service.name we get back.
    assert telemetry_setup._resource().attributes["service.name"] == "service-from-env"

def test_default_sampler_is_parent_based_always_on(clean_env) -> None:
    assert isinstance(telemetry_setup._sampler(), ParentBased)


def test_traceidratio_sampler_is_selected_by_name(clean_env) -> None:
    clean_env.setenv("OTEL_TRACES_SAMPLER", "traceidratio")
    clean_env.setenv("OTEL_TRACES_SAMPLER_ARG", "0.25")
    assert isinstance(telemetry_setup._sampler(), TraceIdRatioBased)


def test_unknown_sampler_fails_at_startup(clean_env) -> None:
    clean_env.setenv("OTEL_TRACES_SAMPLER", "bogus")
    with pytest.raises(ValueError):
        telemetry_setup._sampler()


def test_otlp_exporter_is_batched(clean_env) -> None:
    clean_env.setenv("OTEL_TRACES_EXPORTER", "otlp")
    assert isinstance(telemetry_setup._span_processor(), BatchSpanProcessor)


def test_none_exporter_adds_no_processor(clean_env) -> None:
    clean_env.setenv("OTEL_TRACES_EXPORTER", "none")
    assert telemetry_setup._span_processor() is None


def test_disable_switch_registers_nothing(clean_env, monkeypatch) -> None:
    monkeypatch.setattr(telemetry_setup, "_provider", None)  # start from "not set up"
    clean_env.setenv("OTEL_SDK_DISABLED", "true")
    telemetry_setup.setup_telemetry()
    assert telemetry_setup._provider is None  # nothing was registered