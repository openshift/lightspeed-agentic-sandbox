"""Readable tests for DeepAgents provider-generation spans."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.helpers import TEST_FILESYSTEM, TEST_WORKFLOW_MAX_TURNS, make_model_route
from tests.unit.core.execution.test_deepagents_generation_spans import (
    _generation_messages,
    _graph_generation_model,
)

_MODEL = "claude-sonnet-4-6"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route_id", "telemetry_provider", "structured_output_method"),
    [
        ("anthropic", "anthropic", "function_calling"),
        ("vertex/anthropic", "gcp.vertex_ai", "json_schema"),
        ("vertex/google", "gcp.vertex_ai", "json_schema"),
        ("bedrock/anthropic", "aws.bedrock", "function_calling"),
    ],
)
async def test_run_agent_query_traces_main_generations_and_raw_shape_response(
    span_exporter,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    route_id: str,
    telemetry_provider: str,
    structured_output_method: str,
) -> None:
    from opentelemetry.trace import SpanKind

    from lightspeed_agent_core.execution_types import ProviderQueryOptions
    from lightspeed_agent_core.executor import AgentExecutor
    from tests.helpers import run_observed_query

    monkeypatch.setenv("CLAUDE_CODE_USE_VERTEX", "1")
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://ignored-endpoint.example.test")
    model = _graph_generation_model()
    model_route = replace(
        make_model_route(Mock(return_value=model), model="claude-trace-test"),
        route=route_id,
        telemetry_provider=telemetry_provider,
        structured_output_method=structured_output_method,
        structured_output_schema_mode=(
            "raw_json_schema" if route_id == "vertex/google" else "pydantic"
        ),
    )

    result = await run_observed_query(
        AgentExecutor(model_route=model_route, mode="batch", filesystem=TEST_FILESYSTEM),
        request=ProviderQueryOptions(
            prompt="Summarize the deployment status using a subagent.",
            system_prompt="Follow instructions.",
            max_turns=TEST_WORKFLOW_MAX_TURNS,
            cwd=str(tmp_path),
            output_schema={
                "title": "OutputModel",
                "type": "object",
                "properties": {"status": {"type": "string"}},
                "required": ["status"],
            },
            tool_output_inspection_enabled=False,
        ),
        model="must-not-override-route",
        timeout_seconds=30,
        audit_enabled=False,
        capture_content=False,
        agenticrun_uid="run-trace-test",
        step="analysis",
    )

    spans = span_exporter.get_finished_spans()
    invocation = next(span for span in spans if span.name == "invoke_agent")
    generations = [
        span
        for span in spans
        if span.name == "chat claude-trace-test"
        and not span.attributes.get("agenticrun.generation.auxiliary")
    ]
    expected_task_parts = [
        {"type": "reasoning", "content": "think-first"},
        {"type": "text", "content": "say-second"},
        {
            "type": "tool_call",
            "id": "task-call",
            "name": "task",
            "arguments": {
                "description": "Inspect the deployment status",
                "subagent_type": "general-purpose",
            },
        },
    ]
    expected_shape_parts = [
        {
            "type": "tool_call",
            "id": "shape-call",
            "name": "OutputModel",
            "arguments": {"status": "parsed"},
        }
    ]
    # Exact sequence excludes the child's response and keeps the raw shape call last.
    assert [_generation_messages(span)[0]["parts"] for span in generations] == [
        expected_task_parts,
        [{"type": "text", "content": "main final answer"}],
        expected_shape_parts,
    ]
    assert result.output["status"] == "parsed"
    assert all(span.kind is SpanKind.CLIENT for span in generations)
    for span in generations:
        assert span.parent is not None
        assert span.parent.span_id == invocation.context.span_id
        attributes = dict(span.attributes)
        assert attributes["agenticrun.uid"] == "run-trace-test"
        assert attributes["agenticrun.phase"] == "analysis"
        assert attributes["gen_ai.operation.name"] == "chat"
        assert attributes["gen_ai.provider.name"] == telemetry_provider
        assert attributes["gen_ai.request.model"] == "claude-trace-test"

    task_attributes = dict(generations[0].attributes)
    assert task_attributes["gen_ai.response.model"] == "observed-backend-model"
    assert task_attributes["gen_ai.response.id"] == "response-task"
    assert list(task_attributes["gen_ai.response.finish_reasons"]) == ["tool_use"]
    assert task_attributes["gen_ai.usage.input_tokens"] == 0
    assert task_attributes["gen_ai.usage.output_tokens"] == 4
    assert task_attributes["gen_ai.usage.reasoning.output_tokens"] == 0

    shape_attributes = dict(generations[2].attributes)
    assert shape_attributes["gen_ai.response.model"] == "shape-observed-model"
    assert shape_attributes["gen_ai.response.id"] == "shape-response-id"
    assert list(shape_attributes["gen_ai.response.finish_reasons"]) == ["end_turn"]
    terminal = json.loads(invocation.attributes["gen_ai.output.messages"])
    assert json.loads(terminal[0]["parts"][0]["content"]) == {"status": "parsed"}
    assert terminal[0]["parts"] != _generation_messages(generations[2])[0]["parts"]
