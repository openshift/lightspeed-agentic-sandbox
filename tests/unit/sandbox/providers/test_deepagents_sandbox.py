"""Tests for DeepAgents provider."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import UTC
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, Literal
from unittest.mock import AsyncMock, MagicMock, Mock, call, patch

import pytest

from lightspeed_agent_core.execution_types import (  # type: ignore[import-untyped]  # type: ignore[import-untyped]
    ResultEvent,
)
from lightspeed_agentic.startup.config import resolve_model_family
from tests.helpers import TEST_FILESYSTEM, TEST_WORKFLOW_MAX_TURNS, make_model_route
from tests.unit.core.execution.test_deepagents import (
    _base_options,
    _capturing_fake_chat_model,
    _collect_events,
    _mock_deepagents_modules,
    _patch_sys_modules,
    _read_file_call,
)

_TEST_WORKSPACE = "/workspace"


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["accepted", "pending", "rejected", "invalid-original-schema"])
async def test_step_limit_recovery_publishes_inspected_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str
) -> None:
    from datetime import datetime

    from langchain_core.messages import AIMessage

    from lightspeed_agent_core.providers.deepagents import DeepAgentsProvider
    from lightspeed_agentic.publish_results.publish import publish_agent_result

    source = tmp_path / "budget.txt"
    source.write_text("ACCEPTED_BUDGET_EVIDENCE\n")
    model, _ = _capturing_fake_chat_model(
        [
            AIMessage(
                content="Partial finding", tool_calls=[_read_file_call("first", str(source))]
            ),
            AIMessage(content="", tool_calls=[_read_file_call("second", str(source))]),
            AIMessage(content="Done."),
        ]
    )
    bound = MagicMock()
    bound.ainvoke = AsyncMock(
        return_value={
            "parsed": {
                "summary": "Recovered",
                "count": 0 if case == "invalid-original-schema" else 1,
            }
        }
    )
    shaper = MagicMock()
    shaper.with_structured_output.return_value = bound
    provider = DeepAgentsProvider(
        make_model_route(Mock(side_effect=[model, MagicMock(), shaper])), filesystem=TEST_FILESYSTEM
    )
    from langgraph.errors import GraphRecursionError

    from lightspeed_agent_core.inspection.errors import ToolResultSafetyInspectionFailed

    inspect = AsyncMock()
    if case == "rejected":
        inspect.side_effect = ToolResultSafetyInspectionFailed()
    monkeypatch.setattr("lightspeed_agent_core.inspection.inspector.inspect_tool_result", inspect)
    options = _base_options(
        cwd=str(tmp_path),
        max_turns=3 if case == "pending" else 4,
        tool_output_inspection_enabled=True,
        output_schema={
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "count": {"type": "integer", "minimum": 1},
            },
            "required": ["summary", "count"],
        },
    )
    if case == "invalid-original-schema":
        with pytest.raises(GraphRecursionError):
            await _collect_events(provider, options)
        bound.ainvoke.assert_awaited_once()
        return
    if case != "accepted":
        error = GraphRecursionError if case == "pending" else ToolResultSafetyInspectionFailed
        with pytest.raises(error):
            await _collect_events(provider, options)
        bound.ainvoke.assert_not_awaited()
        return
    events = await _collect_events(provider, options)
    result = events[-1]
    assert isinstance(result, ResultEvent)
    assert result.step_limit_recovered
    inspect.assert_awaited()
    bound.ainvoke.assert_awaited_once()
    prompt = bound.ainvoke.await_args.args[0][-1].content
    assert "ACCEPTED_BUDGET_EVIDENCE" in prompt
    assert 'source="read_file"' in prompt
    assert str(source) in prompt

    api = MagicMock()
    now = datetime.now(UTC)
    publish_agent_result(
        {
            "apiVersion": "agentic.openshift.io/v1alpha1",
            "kind": "AnalysisResult",
            "metadata": {"name": "recovered", "namespace": "test"},
        },
        json.loads(result.text),
        started_at=now,
        completed_at=now,
        step_limit_recovered=result.step_limit_recovered,
        api=api,
    )
    status = api.replace_namespaced_custom_object_status.call_args.kwargs["body"]["status"]
    conditions = {condition["type"]: condition for condition in status["conditions"]}
    assert conditions["Completed"]["reason"] == "Succeeded"
    assert conditions["ResultMayBeIncomplete"]["reason"] == "StepLimitReached"


@pytest.mark.asyncio
@pytest.mark.parametrize("reasoning", [None, {"thinking": {"type": "adaptive"}}])
@pytest.mark.parametrize(
    ("route_id", "telemetry_provider", "method"),
    [
        ("anthropic", "anthropic", "function_calling"),
        ("anthropic", "anthropic", "sonnet-5-5"),
        ("vertex/anthropic", "gcp.vertex_ai", "sonnet-5-5"),
        ("bedrock/anthropic", "aws.bedrock", "sonnet-5-5"),
        ("anthropic", "anthropic", "opus-5-5"),
        ("vertex/anthropic", "gcp.vertex_ai", "opus-5-5"),
        ("bedrock/anthropic", "aws.bedrock", "fable-5-1"),
        ("anthropic", "anthropic", "fable-5-1"),
        ("anthropic", "anthropic", "json_schema"),
        ("vertex/anthropic", "gcp.vertex_ai", "json_schema"),
        ("vertex/google", "gcp.vertex_ai", "json_schema"),
        ("openai", "openai", "json_schema"),
        ("bedrock/mantle", "aws.bedrock", "json_schema"),
        ("openai-compatible", "openai", "json_schema"),
        ("bedrock/anthropic", "aws.bedrock", "function_calling"),
    ],
)
async def test_resolved_route_controls_all_model_roles(
    monkeypatch: pytest.MonkeyPatch,
    route_id: str,
    telemetry_provider: str,
    method: Literal["function_calling", "json_schema", "sonnet-5-5", "opus-5-5", "fable-5-1"],
    reasoning: dict[str, Any] | None,
) -> None:
    from lightspeed_agent_core.providers import deepagents as mod
    from lightspeed_agent_core.providers.models.openai import (
        native_openai_structured_output_schema,
        openai_compatible_structured_output_schema,
    )

    # Routing has already happened; conflicting stale env flags must be irrelevant.
    monkeypatch.setenv("CLAUDE_CODE_USE_VERTEX", "1")
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://different-endpoint.example.test")
    message = SimpleNamespace(
        type="ai",
        content="agent answer",
        tool_calls=[],
        content_blocks=[],
        usage_metadata={"input_tokens": 3, "output_tokens": 4},
    )

    async def stream(*_args: Any, **_kwargs: Any) -> AsyncIterator[Any]:
        yield message, {"langgraph_node": "agent"}

    agent = MagicMock(astream=stream)
    create_agent = MagicMock(return_value=agent)
    main_model = MagicMock()
    classifier_model = MagicMock(profile={"max_input_tokens": 100_000})
    format_model = MagicMock()
    clients = [Mock(spec=["close"]) for _ in range(3)]
    for model, client in zip((main_model, classifier_model, format_model), clients, strict=True):
        model.__dict__["_client"] = client
    format_model.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value={
            "parsed": {"status": "ok"},
            "raw": SimpleNamespace(usage_metadata={"input_tokens": 5, "output_tokens": 6}),
        }
    )
    create_model = Mock(side_effect=[main_model, classifier_model, format_model])
    named_model = method in {"sonnet-5-5", "opus-5-5", "fable-5-1"}
    anthropic_route = route_id in {"anthropic", "vertex/anthropic", "bedrock/anthropic"}
    model_name = f"claude-{method}" if named_model else "route-selected-model"
    if route_id == "bedrock/anthropic" and named_model:
        model_name = f"global.anthropic.{model_name}-v1:0"
    route = replace(
        make_model_route(create_model, model=model_name),
        route=route_id,
        telemetry_provider=telemetry_provider,
        structured_output_method="function_calling" if named_model else method,
        structured_output_schema_mode=(
            "raw_json_schema"
            if route_id in {"vertex/google", "openai", "openai-compatible"}
            else "pydantic"
        ),
        translate_output_schema={
            "openai": native_openai_structured_output_schema,
            "openai-compatible": openai_compatible_structured_output_schema,
        }.get(route_id),
    )
    schema = {
        "type": "object",
        "properties": {
            "status": {"type": "string"},
            "reference": {"$ref": "#/$defs/Reference"},
            "variant": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
        },
        "required": ["status"],
        "$defs": {
            "Reference": {
                "type": "object",
                "properties": {"enabled": {"type": "boolean"}},
            }
        },
        "allOf": [{"type": "object"}],
        "additionalProperties": False,
    }

    if route_id == "bedrock/mantle":
        from lightspeed_agent_core.providers.model_router import resolve_model_route

        monkeypatch.setenv("LIGHTSPEED_PROVIDER", "bedrock")
        monkeypatch.setenv("LIGHTSPEED_MODEL", "openai.gpt-6-luna")
        route = replace(
            resolve_model_route(model_family=resolve_model_family()), create_model=create_model
        )
        schema["properties"]["nullable"] = {"type": ["string", "null"]}

    with _patch_sys_modules(_mock_deepagents_modules(create_agent, MagicMock())):
        provider = mod.DeepAgentsProvider(route, filesystem=TEST_FILESYSTEM)
        create_model.assert_not_called()
        events = await _collect_events(
            provider,
            _base_options(
                reasoning_config=reasoning,
                output_schema=schema,
            ),
        )

    assert route.model_parameters.max_output_tokens is None
    assert create_model.call_args_list == [
        call(route.model_parameters, reasoning),
        call(route.model_parameters, None),
        call(route.model_parameters, None),
    ]
    assert create_agent.call_args.kwargs["model"] is main_model
    if route_id == "vertex/anthropic":
        classifier_model.with_structured_output.assert_not_called()
        output_config = classifier_model.bind.call_args.kwargs["output_config"]
        assert output_config["format"]["type"] == "json_schema"
    else:
        assert classifier_model.with_structured_output.call_args.kwargs == {
            "method": "json_schema" if anthropic_route else "function_calling",
            "include_raw": True,
        }
    assert "response_format" not in create_agent.call_args.kwargs
    format_model.with_structured_output.assert_called_once()
    shaping_schema = format_model.with_structured_output.call_args.args[0]
    if route_id in {"openai", "bedrock/mantle"}:
        if route_id == "bedrock/mantle":
            assert shaping_schema["schema"]["properties"]["nullable"] == {
                "type": ["string", "null"],
            }
        assert shaping_schema["name"] == "structured_output"
        assert shaping_schema["strict"] is True
        assert shaping_schema["schema"]["properties"]["status"] == {"type": "string"}
        assert shaping_schema["schema"]["additionalProperties"] is False
    elif route_id == "openai-compatible":
        assert shaping_schema["name"] == "structured_output"
        assert shaping_schema["strict"] is False
        # The schema is a pattern-stripped copy (OLS-5065), not the original object.
        assert "pattern" not in json.dumps(shaping_schema["schema"])
        assert shaping_schema["schema"]["properties"]["status"] == {"type": "string"}
    elif route.structured_output_schema_mode == "raw_json_schema":
        assert shaping_schema is schema
    else:
        assert isinstance(shaping_schema, type)
    assert format_model.with_structured_output.call_args.kwargs == {
        "method": "function_calling" if named_model else method,
        "include_raw": True,
    }
    result = next(event for event in events if isinstance(event, ResultEvent))
    assert result.text == '{"status": "ok"}'
    for client in clients:
        client.close.assert_called_once_with()


@pytest.mark.parametrize("inspection_outcome", ["passes", "rejects", "classifier_error"])
@pytest.mark.parametrize("capture_content", [False, True])
@pytest.mark.asyncio
async def test_native_source_evidence_is_independent_of_inspection_admission(
    inspection_outcome: str,
    capture_content: bool,
    span_exporter,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    from functools import partial

    import deepagents
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool

    from lightspeed_agent_core.inspection.errors import ToolResultSafetyInspectionFailed
    from lightspeed_agent_core.inspection.inspector import inspect_tool_result
    from lightspeed_agent_core.inspection.models import ClassifierDecision
    from lightspeed_agent_core.providers import deepagents as mod
    from lightspeed_agentic.execution.run_agent import run_agent_query
    from lightspeed_agentic.telemetry.tracing import OTLPJsonStdoutExporter

    monkeypatch.delenv("CLAUDE_CODE_USE_VERTEX", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_USE_BEDROCK", raising=False)

    model_inputs: list[list[Any]] = []

    class GenerationModel(FakeMessagesListChatModel):
        def bind_tools(self, _tools: Any, **_kwargs: Any) -> GenerationModel:
            return self

        def _generate(
            self, messages: list[Any], stop: Any = None, run_manager: Any = None, **kwargs: Any
        ) -> Any:
            model_inputs.append(messages)
            return super()._generate(messages, stop, run_manager, **kwargs)

    reject_result = inspection_outcome != "passes"
    approved_call = {
        "type": "tool_call",
        "id": "approved-call",
        "name": "approved_lookup",
        "args": {},
    }
    rejected_call = {
        "type": "tool_call",
        "id": "rejected-call",
        "name": "rejected_lookup",
        "args": {},
    }
    tool_calls = [approved_call]
    if reject_result:
        tool_calls.append(rejected_call)
    responses = [
        AIMessage(
            content_blocks=tool_calls,
            response_metadata={"output_version": "v1"},
        )
    ]
    if not reject_result:
        responses.append(AIMessage(content="Approved result released"))
    model = GenerationModel(responses=responses)

    @tool("approved_lookup")
    def approved_lookup() -> str:
        """Return a result that passes the test inspector."""
        return "APPROVED-SIBLING-SECRET"

    @tool("rejected_lookup")
    def rejected_lookup() -> str:
        """Return a result that the test inspector rejects."""
        return "REJECTED-RESULT-SECRET"

    create_agent = deepagents.create_deep_agent

    def create_agent_with_tools(**kwargs: Any) -> Any:
        kwargs["tools"] = [approved_lookup, rejected_lookup]
        return create_agent(**kwargs)

    class ClassifierModel:
        profile: ClassVar[dict[str, int] | None] = None

    class ScriptedClassifier:
        async def classify(self, request: Any, **_kwargs: Any) -> Any:
            if request.tool_name == "rejected_lookup":
                if inspection_outcome == "classifier_error":
                    raise ValueError("invalid classifier response")
                return ClassifierDecision(injectionDetected=True, category="unknown")
            return ClassifierDecision(injectionDetected=False, category="none")

    retry_delays: list[float] = []

    async def no_sleep(delay: float) -> None:
        retry_delays.append(delay)

    events: list[Any] = []

    class ObservedProvider(mod.DeepAgentsProvider):
        async def query(self, options: Any) -> Any:
            async for event in super().query(options):
                events.append(event)
                yield event

    monkeypatch.setattr(deepagents, "create_deep_agent", create_agent_with_tools)
    model_route = make_model_route(
        Mock(side_effect=[model, ClassifierModel()]), model="claude-inspection-test"
    )
    with (
        patch(
            "lightspeed_agent_core.inspection.client.LangChainClassifierClient",
            return_value=ScriptedClassifier(),
        ),
        patch(
            "lightspeed_agent_core.inspection.inspector.inspect_tool_result",
            new=partial(inspect_tool_result, sleep=no_sleep),
        ),
    ):
        query = run_agent_query(
            ObservedProvider(model_route, filesystem=TEST_FILESYSTEM),
            prompt="Inspect the two local lookup results.",
            system_prompt="Follow instructions.",
            output_schema=None,
            context=None,
            skills_dir=str(tmp_path),
            model="claude-inspection-test",
            max_turns=TEST_WORKFLOW_MAX_TURNS,
            timeout_seconds=30,
            tool_output_inspection_enabled=True,
            audit_enabled=True,
            capture_content=capture_content,
            agenticrun_uid="source-evidence-run",
            step="analysis",
        )
        if reject_result:
            with pytest.raises(ToolResultSafetyInspectionFailed):
                await query
        else:
            result = await query
            assert result.output["summary"] == "Approved result released"

    spans = span_exporter.get_finished_spans()
    tool_spans = [
        span
        for span in spans
        if span.name in ("execute_tool approved_lookup", "execute_tool rejected_lookup")
    ]
    if reject_result:
        assert len(tool_spans) == 2
        assert {span.attributes["gen_ai.tool.call.id"] for span in tool_spans} == {
            "approved-call",
            "rejected-call",
        }
        assert not any(event.type in ("tool_result", "result") for event in events)
        assert len(model_inputs) == 1
        root = next(span for span in spans if span.name == "invoke_agent")
        assert root.status.status_code.name == "ERROR"
        assert "gen_ai.output.messages" not in root.attributes
        for span in tool_spans:
            expected = (
                "APPROVED-SIBLING-SECRET"
                if span.attributes["gen_ai.tool.call.id"] == "approved-call"
                else "REJECTED-RESULT-SECRET"
            )
            assert json.loads(span.attributes["gen_ai.tool.call.result"]) == {"content": expected}
            assert span.status.status_code.name == "UNSET"
            assert "error.type" not in span.attributes
            assert span.parent.span_id == root.context.span_id
            assert span.attributes["agenticrun.uid"] == "source-evidence-run"
            assert span.attributes["agenticrun.phase"] == "analysis"
        other_spans = [span for span in spans if span not in tool_spans]
        other_attributes = str([dict(span.attributes) for span in other_spans])
        assert "APPROVED-SIBLING-SECRET" not in other_attributes
        assert "REJECTED-RESULT-SECRET" not in other_attributes
        inspection = next(
            span
            for span in spans
            if span.name == "tool_result.inspection"
            and span.attributes["gen_ai.tool.call.id"] == "rejected-call"
        )
        assert inspection.attributes["inspection.outcome"] == (
            "classifier_error" if inspection_outcome == "classifier_error" else "malicious"
        )
    else:
        assert len(tool_spans) == 1
        tool_attrs = dict(tool_spans[0].attributes)
        assert tool_attrs["gen_ai.tool.call.id"] == "approved-call"
        assert json.loads(tool_attrs["gen_ai.tool.call.result"]) == {
            "content": "APPROVED-SIBLING-SECRET"
        }

    assert retry_delays == ([0.5, 1.0] if inspection_outcome == "classifier_error" else [])
    assert "APPROVED-SIBLING-SECRET" not in caplog.text
    assert "REJECTED-RESULT-SECRET" not in caplog.text
    capsys.readouterr()
    OTLPJsonStdoutExporter(capture_content=capture_content).export(spans)
    compliance_copy = capsys.readouterr().out
    assert ("APPROVED-SIBLING-SECRET" in compliance_copy) is capture_content
    if reject_result:
        assert ("REJECTED-RESULT-SECRET" in compliance_copy) is capture_content


def test_streamed_reasoning_chunks_form_one_thinking_log(caplog: pytest.LogCaptureFixture) -> None:
    """A streaming chunk is not a completed reasoning block."""
    from langchain_core.messages import AIMessageChunk

    from lightspeed_agent_core.providers.deepagents import _process_ai_message
    from lightspeed_agentic.telemetry.logging import EventLogger

    caplog.set_level(logging.INFO, logger="lightspeed_agentic")
    event_logger = EventLogger("run")
    for word in ("The", " root", " cause"):
        chunk = AIMessageChunk(content=[{"type": "reasoning", "reasoning": word}])
        events, *_ = _process_ai_message(chunk, include_tool_calls=False)
        for event in events:
            event_logger.log(event)
    event_logger.log(ResultEvent(text="Done"))

    thinking_lines = [
        record.message
        for record in caplog.records
        if record.message.startswith("[provider:run] thinking:")
    ]
    assert thinking_lines == ["[provider:run] thinking: The root cause"]


def test_long_streamed_reasoning_is_logged_without_truncation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Buffering long streams must not discard characters at the log cap."""
    from langchain_core.messages import AIMessageChunk

    from lightspeed_agent_core.providers.deepagents import _process_ai_message
    from lightspeed_agentic.telemetry.logging import EventLogger

    caplog.set_level(logging.INFO, logger="lightspeed_agentic")
    event_logger = EventLogger("run")
    for piece in ("a" * 900, "b" * 900, "c" * 900):
        chunk = AIMessageChunk(content=[{"type": "reasoning", "reasoning": piece}])
        events, *_ = _process_ai_message(chunk, include_tool_calls=False)
        for event in events:
            event_logger.log(event)
    event_logger.log(ResultEvent(text="Done"))

    prefix = "[provider:run] thinking: "
    cont_prefix = "[provider:run] thinking (cont.): "
    thinking = []
    for record in caplog.records:
        if record.message.startswith(prefix):
            thinking.append(record.message.removeprefix(prefix))
        elif record.message.startswith(cont_prefix):
            thinking.append(record.message.removeprefix(cont_prefix))
    assert "".join(thinking) == "a" * 900 + "b" * 900 + "c" * 900
    assert len(thinking) <= 2
    assert all(len(part) <= 2000 for part in thinking)
