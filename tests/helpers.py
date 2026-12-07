"""Shared offline model, runner, and OTLP helpers for tests."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from typing import Any

import grpc
import pytest
from opentelemetry import trace
from opentelemetry._logs import _internal as log_globals
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceResponse
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)

from lightspeed_agent_core.execution_types import ProviderQueryOptions
from lightspeed_agent_core.executor import AgentExecutor
from lightspeed_agent_core.inspection.errors import ToolResultSafetyInspectionFailed
from lightspeed_agent_core.providers.deepagents import DeepAgentsFilesystemPolicy
from lightspeed_agent_core.providers.model_router import (
    ModelCreator,
    ModelParameters,
    ResolvedModelRoute,
)
from lightspeed_agent_core.providers.token_usage import InvocationUsage
from lightspeed_agentic.execution.run_agent import (
    AgentResult,
    observe_batch,
)

# Workflow budgets include SDK middleware graph steps, not just model calls.
TEST_WORKFLOW_MAX_TURNS = 20


TEST_FILESYSTEM = DeepAgentsFilesystemPolicy(
    startup_input_dir=Path("/test-startup-input"),
    artifacts_dir=Path.home() / ".deepagents",
    inherit_shell_env=True,
)


def make_model_route(
    create_model: ModelCreator, *, model: str = "claude-sonnet-4-6"
) -> ResolvedModelRoute:
    """Build an explicit route around an offline test model constructor."""
    return ResolvedModelRoute(
        route="anthropic",
        model=model,
        create_model=create_model,
        model_parameters=ModelParameters(model=model),
        telemetry_provider="anthropic",
        structured_output_method="function_calling",
    )


@pytest.fixture
def otlp_requests(monkeypatch: pytest.MonkeyPatch) -> Iterator[Queue[bytes]]:
    """Receive actual gRPC wire payloads; keep exporter and encoding code real."""
    from lightspeed_agentic.telemetry import tracing

    assert tracing._state.tracer_provider is None
    assert tracing._state.logger_provider is None
    requests: Queue[bytes] = Queue()

    def receive_trace(payload: bytes, _context: Any) -> ExportTraceServiceResponse:
        requests.put(payload)
        return ExportTraceServiceResponse()

    def receive_logs(_payload: bytes, _context: Any) -> ExportLogsServiceResponse:
        return ExportLogsServiceResponse()

    with ThreadPoolExecutor(max_workers=2) as executor:
        server = grpc.server(executor)
        server.add_generic_rpc_handlers(
            [
                grpc.method_handlers_generic_handler(
                    service,
                    {
                        "Export": grpc.unary_unary_rpc_method_handler(
                            handler,
                            response_serializer=lambda response: response.SerializeToString(),
                        )
                    },
                )
                for service, handler in (
                    ("opentelemetry.proto.collector.trace.v1.TraceService", receive_trace),
                    ("opentelemetry.proto.collector.logs.v1.LogsService", receive_logs),
                )
            ]
        )
        port = server.add_insecure_port("127.0.0.1:0")
        assert port, "Could not bind the local OTLP receiver"
        server.start()
        monkeypatch.setattr(trace, "_TRACER_PROVIDER", None)
        monkeypatch.setattr(trace._TRACER_PROVIDER_SET_ONCE, "_done", False)
        monkeypatch.setattr(log_globals, "_LOGGER_PROVIDER", None)
        monkeypatch.setattr(log_globals._LOGGER_PROVIDER_SET_ONCE, "_done", False)
        logging_levels = [
            (logger, logger.level)
            for logger in (
                logging.getLogger(),
                logging.getLogger("lightspeed_agent_core.telemetry.audit"),
            )
        ]
        for signal in ("", "_TRACES", "_LOGS"):
            prefix = f"OTEL_EXPORTER_OTLP{signal}"
            monkeypatch.setenv(f"{prefix}_ENDPOINT", f"http://127.0.0.1:{port}")
            monkeypatch.setenv(f"{prefix}_PROTOCOL", "grpc")
            monkeypatch.setenv(f"{prefix}_INSECURE", "true")
            monkeypatch.setenv(f"{prefix}_TIMEOUT", "2")
            monkeypatch.delenv(f"{prefix}_HEADERS", raising=False)
        monkeypatch.setenv("OTEL_TRACES_SAMPLER", "always_on")
        try:
            yield requests
        finally:
            try:
                tracing.shutdown_tracer()
            finally:
                for logger, level in logging_levels:
                    logger.setLevel(level)
                assert server.stop(grace=0).wait(timeout=5), "OTLP receiver failed to stop"


def _value(value: Any) -> Any:
    field = value.WhichOneof("value")
    assert field is not None, "Exported attribute has no value"
    if field == "array_value":
        return [_value(item) for item in value.array_value.values]
    if field == "kvlist_value":
        return {item.key: _value(item.value) for item in value.kvlist_value.values}
    return getattr(value, field)


def attributes(span: Any) -> dict[str, Any]:
    """Preserve protobuf scalar types, explicit zero, and missing attributes."""
    return {attribute.key: _value(attribute.value) for attribute in span.attributes}


def exported_spans(requests: Queue[bytes]) -> list[Any]:
    spans = []
    while not requests.empty():
        request = ExportTraceServiceRequest.FromString(requests.get_nowait())
        for resource in request.resource_spans:
            assert attributes(resource.resource)["service.name"] == "lightspeed-agentic-sandbox"
            for scope in resource.scope_spans:
                assert scope.scope.name != "gcp.vertex.agent"
                spans.extend(scope.spans)
    return spans


@pytest.fixture
def wire_trace(
    otlp_requests: Queue[bytes], monkeypatch: pytest.MonkeyPatch
) -> Callable[[], list[Any]]:
    """Start the production trace runtime and expose flushed, decoded OTLP spans."""
    from lightspeed_agentic.telemetry import tracing

    monkeypatch.setenv("LIGHTSPEED_AUDIT_ENABLED", "false")
    monkeypatch.setenv("LIGHTSPEED_CAPTURE_CONTENT", "false")
    tracing.init_tracer(agenticrun_uid="wire-run", agenticrun_phase="analysis")

    def collect() -> list[Any]:
        assert tracing._state.tracer_provider.force_flush(timeout_millis=5000)
        return exported_spans(otlp_requests)

    return collect


def scripted_model(responses: list[Any], *, inputs: list[list[Any]] | None = None) -> Any:
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import ToolMessage

    class ScriptedModel(FakeMessagesListChatModel):
        def bind_tools(self, _tools: Any, **_kwargs: Any) -> ScriptedModel:
            return self

        def _generate(self, messages: list[Any], *args: Any, **kwargs: Any) -> Any:
            if inputs is not None:
                inputs.append(list(messages))
            for message in messages:
                if isinstance(message, ToolMessage):
                    assert message.status == "success", message.content
            return super()._generate(messages, *args, **kwargs)

    return ScriptedModel(responses=responses)


def messages(span: Any) -> list[dict[str, Any]]:
    return json.loads(attributes(span)["gen_ai.output.messages"])


async def run_traced_query(
    provider: Any,
    cwd: Path,
    *,
    schema: dict[str, Any] | None = None,
    model: str = "requested-model",
) -> Any:

    return await run_observed_query(
        provider,
        request=ProviderQueryOptions(
            prompt="Inspect the available evidence and report it.",
            system_prompt="Report only observed evidence.",
            max_turns=TEST_WORKFLOW_MAX_TURNS,
            cwd=str(cwd),
            output_schema=schema,
            tool_output_inspection_enabled=False,
            usage=InvocationUsage(route_model=model),
        ),
        model=model,
        timeout_seconds=10,
        audit_enabled=False,
        capture_content=False,
        agenticrun_uid="wire-run",
        step="analysis",
        traceparent="00-0123456789abcdef0123456789abcdef-0123456789abcdef-01",
    )


def invocation(spans: list[Any]) -> Any:
    roots = [span for span in spans if span.name == "invoke_agent"]
    assert len(roots) == 1
    root = roots[0]
    assert root.trace_id.hex() == "0123456789abcdef0123456789abcdef"
    assert root.parent_span_id.hex() == "0123456789abcdef"
    for span in spans:
        assert span.trace_id == root.trace_id
        if span is not root:
            assert span.parent_span_id == root.span_id
    return root


async def run_observed_query(
    executor: AgentExecutor,
    *,
    request: ProviderQueryOptions,
    model: str,
    timeout_seconds: int,
    audit_enabled: bool = False,
    capture_content: bool = False,
    agenticrun_uid: str = "",
    traceparent: str | None = None,
    step: str = "",
) -> AgentResult:
    """Drive the telemetry observer with a prepared request, without batch startup."""
    with observe_batch(
        request=request,
        model=model,
        timeout_seconds=timeout_seconds,
        captures_native_tool_spans=executor.captures_native_tool_spans,
        audit_enabled=audit_enabled,
        capture_content=capture_content,
        agenticrun_uid=agenticrun_uid,
        traceparent=traceparent,
        step=step,
    ) as (on_event, finish):
        try:
            async with asyncio.timeout(timeout_seconds):
                terminal = await executor.batch_query(request=request, on_event=on_event)
        except ToolResultSafetyInspectionFailed:
            raise
        except Exception as exc:
            return finish(exc)
        else:
            return finish(terminal)
