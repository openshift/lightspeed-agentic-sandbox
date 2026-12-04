"""Tests for shared OpenTelemetry span helpers."""

from opentelemetry import trace

from lightspeed_agent_core.telemetry.tracing import get_tracer


def test_get_tracer_returns_opentelemetry_tracer() -> None:
    tracer = get_tracer()
    assert isinstance(tracer, trace.Tracer)
