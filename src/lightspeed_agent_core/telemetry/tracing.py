"""Span helpers that use the host process's OpenTelemetry provider."""

from __future__ import annotations

import json
from collections.abc import Mapping

from opentelemetry import trace
from opentelemetry.context import Context, create_key, get_value, set_value
from opentelemetry.trace import Span, SpanKind
from opentelemetry.util.types import AttributeValue

_TRACER_NAME = "lightspeed_agentic"
AUXILIARY_GENERATION_ATTRIBUTE = "lightspeed.generation.auxiliary"
_CORRELATION_KEY = create_key("lightspeed.span.correlation")
_AUXILIARY_ALIAS_KEY = create_key("lightspeed.generation.auxiliary_alias")


def with_span_correlation(
    context: Context,
    attributes: Mapping[str, AttributeValue],
    *,
    auxiliary_generation_alias: str | None = None,
) -> Context:
    """Supply host-selected correlation without copying parent span attributes."""
    context = set_value(_CORRELATION_KEY, dict(attributes), context)
    return set_value(_AUXILIARY_ALIAS_KEY, auxiliary_generation_alias, context)


def span_correlation(context: Context | None) -> dict[str, AttributeValue]:
    """Return a copy of explicitly scoped host attributes."""
    attributes = get_value(_CORRELATION_KEY, context)
    return dict(attributes) if isinstance(attributes, dict) else {}


def get_tracer() -> trace.Tracer:
    """Get a tracer instance for creating spans."""
    return trace.get_tracer(_TRACER_NAME)


def start_generation_span(
    operation: str,
    model: str,
    provider: str,
    *,
    parent_context: Context,
    auxiliary: bool = False,
) -> Span:
    """Start a model generation without changing the active SDK/log context."""
    attributes: dict[str, AttributeValue] = {
        **span_correlation(parent_context),
        "gen_ai.operation.name": operation,
        "gen_ai.request.model": model,
        "gen_ai.provider.name": provider,
    }
    if auxiliary:
        attributes[AUXILIARY_GENERATION_ATTRIBUTE] = True
        alias = get_value(_AUXILIARY_ALIAS_KEY, parent_context)
        if isinstance(alias, str) and alias:
            attributes.setdefault(alias, True)
    return get_tracer().start_span(
        f"{operation} {model}",
        kind=SpanKind.CLIENT,
        context=parent_context,
        attributes=attributes,
    )


def set_json_span_attribute(span: Span, name: str, value: object) -> None:
    """Set a span attribute to compact UTF-8-safe JSON when recording."""
    if span.is_recording():
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        span.set_attribute(
            name,
            encoded.encode("utf-8", errors="backslashreplace").decode("utf-8"),
        )
