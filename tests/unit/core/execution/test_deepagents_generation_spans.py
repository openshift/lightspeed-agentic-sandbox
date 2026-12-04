"""Readable tests for DeepAgents provider-generation spans."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import pytest

from lightspeed_agent_core.telemetry.tracing import (
    AUXILIARY_GENERATION_ATTRIBUTE,
    with_span_correlation,
)
from tests.helpers import make_model_route

_MODEL = "claude-sonnet-4-6"


@pytest.mark.parametrize("in_content", [False, True])
def test_generation_records_reasoning_and_complete_tool_call_once(in_content: bool) -> None:
    from langchain_core.messages import AIMessage

    from lightspeed_agent_core.providers.deepagents import _generation_parts

    call = {"type": "tool_call", "id": "call_replay", "name": "lookup_status", "args": {}}
    message = AIMessage(
        content=[{"type": "reasoning", "reasoning": "Check status first."}]
        + ([call] if in_content else []),
        tool_calls=[call],
        response_metadata={"output_version": "v1"},
    )

    assert _generation_parts(message) == [
        {"type": "reasoning", "content": "Check status first."},
        {"type": "tool_call", "id": "call_replay", "name": "lookup_status", "arguments": {}},
    ]


def test_streamed_openai_reasoning_and_split_tool_call_are_traced_once() -> None:
    from langchain_core.messages import AIMessageChunk
    from langchain_openai import ChatOpenAI

    from lightspeed_agent_core.providers.deepagents import _generation_parts
    from lightspeed_agent_core.providers.models.openai import _chat_model_with_observed_metadata

    model = _chat_model_with_observed_metadata(ChatOpenAI)(
        model="gemma", api_key="unused", output_version="v1", use_responses_api=False
    )
    deltas = [
        {"role": "assistant", "reasoning_content": "Check status first."},
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call_replay",
                    "type": "function",
                    "function": {"name": "lookup_status", "arguments": ""},
                }
            ]
        },
        {"tool_calls": [{"index": 0, "function": {"arguments": '{"scope":'}}]},
        {"tool_calls": [{"index": 0, "function": {"arguments": '"local"}'}}]},
        {},
    ]
    chunks = []
    for index, delta in enumerate(deltas):
        chunk = model._convert_chunk_to_generation_chunk(
            {
                "id": "replay",
                "model": "gemma",
                "choices": [
                    {
                        "index": 0,
                        "delta": delta,
                        "finish_reason": "tool_calls" if index == len(deltas) - 1 else None,
                    }
                ],
            },
            AIMessageChunk,
            {},
        )
        assert chunk is not None
        chunk.message.response_metadata["output_version"] = "v1"
        chunks.append(chunk)
    message = (chunks[0] + chunks[1:]).message
    assert _generation_parts(message) == [
        {"type": "reasoning", "content": "Check status first."},
        {
            "type": "tool_call",
            "id": "call_replay",
            "name": "lookup_status",
            "arguments": {"scope": "local"},
        },
    ]


@pytest.mark.parametrize("thinking", ["", "observed Vertex reasoning"])
def test_vertex_native_thinking_block_retains_observed_text_and_order(thinking: str) -> None:
    from langchain_core.messages import AIMessage

    from lightspeed_agent_core.providers.deepagents import _generation_parts

    message = AIMessage(
        content=[
            {"type": "thinking", "thinking": thinking},
            {"type": "text", "text": "answer"},
            {"type": "redacted_thinking", "data": "opaque-do-not-invent-text"},
        ],
        response_metadata={"model_name": "observed-vertex-model"},
    )
    assert message.content_blocks[0]["type"] == "non_standard"
    assert _generation_parts(message) == [
        {"type": "reasoning", "content": thinking},
        {"type": "text", "content": "answer"},
    ]


@pytest.fixture
def generation_callback(
    span_exporter: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[Any, Any]]:
    """Provide the main-generation callback and its correlated invocation parent."""
    from opentelemetry import trace
    from opentelemetry.trace import SpanKind

    from lightspeed_agent_core.providers.deepagents import _create_generation_callback

    del span_exporter  # Fixture dependency installs the tracer before creating the parent.

    monkeypatch.delenv("CLAUDE_CODE_USE_VERTEX", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_USE_BEDROCK", raising=False)
    parent = trace.get_tracer("test").start_span(
        "invoke_agent",
        kind=SpanKind.INTERNAL,
        attributes={"parent.only": "not inherited"},
    )
    callback = _create_generation_callback(
        make_model_route(Mock(), model=_MODEL),
        with_span_correlation(
            trace.set_span_in_context(parent),
            {"host.run.id": "parent-uid", "host.phase": "analysis"},
        ),
        main_name=None,
    )
    try:
        yield callback, parent
    finally:
        parent.end()


def _generation_messages(span: Any) -> list[dict[str, Any]]:
    return json.loads(span.attributes["gen_ai.output.messages"])


def _graph_generation_model() -> Any:
    """Script main task, child reply, main final, then raw structured-output response."""
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatResult

    class GraphGenerationModel(FakeMessagesListChatModel):
        def bind_tools(self, _tools: Any, **_kwargs: Any) -> GraphGenerationModel:
            return self

        def _generate(
            self,
            messages: list[Any],
            stop: list[str] | None = None,
            run_manager: Any = None,
            **kwargs: Any,
        ) -> ChatResult:
            result = super()._generate(
                messages,
                stop=stop,
                run_manager=run_manager,
                **kwargs,
            )
            response = result.generations[0].message
            if any(call.get("name") == "OutputModel" for call in response.tool_calls):
                return ChatResult(
                    generations=result.generations,
                    llm_output={
                        "model": "shape-observed-model",
                        "id": "shape-response-id",
                        "stop_reason": "end_turn",
                    },
                )
            return result

    # The shared fake model is consumed in this order by the graph:
    # main task -> general-purpose child -> main final answer -> raw OutputModel call.
    return GraphGenerationModel(
        responses=[
            AIMessage(
                content_blocks=[
                    {"type": "reasoning", "reasoning": "think-first"},
                    {"type": "text", "text": "say-second"},
                    {
                        "type": "tool_call",
                        "id": "task-call",
                        "name": "task",
                        "args": {
                            "description": "Inspect the deployment status",
                            "subagent_type": "general-purpose",
                        },
                    },
                ],
                response_metadata={
                    "output_version": "v1",
                    "model": "observed-backend-model",
                    "id": "response-task",
                    "stop_reason": "tool_use",
                },
                usage_metadata={
                    "input_tokens": 0,
                    "output_tokens": 4,
                    "total_tokens": 4,
                    "output_token_details": {"reasoning": 0},
                },
            ),
            AIMessage(
                content_blocks=[{"type": "text", "text": "child report"}],
                response_metadata={"output_version": "v1"},
            ),
            AIMessage(
                content_blocks=[{"type": "text", "text": "main final answer"}],
                response_metadata={"output_version": "v1"},
            ),
            AIMessage(
                content_blocks=[
                    {
                        "type": "tool_call",
                        "id": "shape-call",
                        "name": "OutputModel",
                        "args": {"status": "parsed"},
                    }
                ],
                response_metadata={"output_version": "v1"},
                usage_metadata={
                    "input_tokens": 2,
                    "output_tokens": 0,
                    "total_tokens": 2,
                },
            ),
        ]
    )


def _partial_response_model(
    blocked_after_partial: asyncio.Event | None = None,
) -> Any:
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage, AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk

    class PartialResponseModel(FakeMessagesListChatModel):
        async def _astream(
            self,
            messages: list[Any],
            stop: list[str] | None = None,
            **kwargs: Any,
        ) -> AsyncIterator[ChatGenerationChunk]:
            del messages, stop, kwargs
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content=[
                        {"type": "thinking", "thinking": "partial-reasoning"},
                        {"type": "text", "text": "partial-text"},
                        {
                            "type": "tool_use",
                            "id": "partial-call",
                            "name": "execute",
                            "input": {},
                        },
                    ],
                    tool_call_chunks=[
                        {
                            "id": "partial-call",
                            "name": "execute",
                            "args": '{"command":',
                            "index": 0,
                        }
                    ],
                    response_metadata={
                        "model_provider": "anthropic",
                        "model_name": "observed-partial-model",
                        "id": "partial-response",
                    },
                    usage_metadata={
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                        "output_token_details": {"reasoning": 0},
                    },
                )
            )
            if blocked_after_partial is not None:
                blocked_after_partial.set()
                await asyncio.Event().wait()
            raise RuntimeError("partial generation failed")

    return PartialResponseModel(
        responses=[AIMessage(content="unused")],
        output_version="v0",
    )


@pytest.mark.asyncio
async def test_generation_callback_preserves_empty_output_and_omits_missing_metadata(
    span_exporter,
    generation_callback: tuple[Any, Any],
) -> None:
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage
    from opentelemetry.trace import SpanKind

    callback, parent = generation_callback
    model = FakeMessagesListChatModel(responses=[AIMessage(content="")])

    await model.ainvoke("main", config={"callbacks": [callback]})

    spans = [span for span in span_exporter.get_finished_spans() if span.name == f"chat {_MODEL}"]
    assert len(spans) == 1
    attributes = dict(spans[0].attributes)
    assert _generation_messages(spans[0]) == [
        {"role": "assistant", "parts": [{"type": "text", "content": ""}]}
    ]
    for attribute in (
        "gen_ai.response.model",
        "gen_ai.response.id",
        "gen_ai.response.finish_reasons",
        "gen_ai.usage.input_tokens",
        "gen_ai.usage.output_tokens",
        "gen_ai.usage.reasoning.output_tokens",
    ):
        assert attribute not in attributes
    assert spans[0].kind is SpanKind.CLIENT
    assert spans[0].parent is not None
    assert spans[0].parent.span_id == parent.context.span_id
    assert attributes["host.run.id"] == "parent-uid"
    assert attributes["host.phase"] == "analysis"
    assert "parent.only" not in attributes


@pytest.mark.asyncio
async def test_generation_callback_falls_back_to_llm_output_metadata(
    span_exporter,
    generation_callback: tuple[Any, Any],
) -> None:
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, LLMResult

    callback, _parent = generation_callback
    run_id = uuid4()
    await callback.on_chat_model_start({}, [], run_id=run_id, tags=None, metadata=None)
    response = LLMResult(
        generations=[
            [
                ChatGeneration(
                    message=AIMessage(
                        content_blocks=[{"type": "text", "text": "fallback response"}],
                        response_metadata={},
                    ),
                    generation_info={},
                )
            ]
        ],
        llm_output={
            "model": "llm-output-model",
            "id": "llm-output-response-id",
            "stop_reason": "end_turn",
        },
    )
    await callback.on_llm_end(response, run_id=run_id)

    span = next(
        span for span in span_exporter.get_finished_spans() if span.name == f"chat {_MODEL}"
    )
    attributes = dict(span.attributes)
    assert attributes["gen_ai.response.model"] == "llm-output-model"
    assert attributes["gen_ai.response.id"] == "llm-output-response-id"
    assert list(attributes["gen_ai.response.finish_reasons"]) == ["end_turn"]
    assert _generation_messages(span) == [
        {"role": "assistant", "parts": [{"type": "text", "content": "fallback response"}]}
    ]


@pytest.mark.parametrize(
    ("metadata", "tags"),
    [
        pytest.param({"lc_agent_name": "general-purpose"}, [], id="named-subagent"),
        pytest.param({"lc_source": "summarization"}, [], id="summarization"),
        pytest.param({}, ["nostream"], id="nostream-classifier"),
    ],
)
@pytest.mark.asyncio
async def test_generation_callback_labels_subagents_summarization_and_nostream_as_auxiliary(
    metadata: dict[str, str],
    tags: list[str],
    span_exporter,
    generation_callback: tuple[Any, Any],
) -> None:
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage

    callback, _parent = generation_callback
    model = FakeMessagesListChatModel(responses=[AIMessage(content="excluded response")])

    await model.ainvoke(
        "excluded request",
        config={"callbacks": [callback], "tags": tags, "metadata": metadata},
    )

    spans = [span for span in span_exporter.get_finished_spans() if span.name == f"chat {_MODEL}"]
    assert len(spans) == 1
    assert spans[0].attributes[AUXILIARY_GENERATION_ATTRIBUTE] is True


@pytest.mark.asyncio
async def test_generation_callback_closes_interrupted_span_idempotently(
    span_exporter,
    generation_callback: tuple[Any, Any],
) -> None:
    from opentelemetry.trace import StatusCode

    callback, _parent = generation_callback
    await callback.on_chat_model_start({}, [], run_id=uuid4(), tags=None, metadata=None)
    callback.close_open("generation_interrupted")
    finished_count = len(span_exporter.get_finished_spans())
    callback.close_open("later_error")

    assert len(span_exporter.get_finished_spans()) == finished_count
    interrupted = [
        span
        for span in span_exporter.get_finished_spans()
        if span.name == f"chat {_MODEL}" and span.attributes.get("error.type")
    ]
    assert len(interrupted) == 1
    assert interrupted[0].attributes["error.type"] == "generation_interrupted"
    assert interrupted[0].status.status_code == StatusCode.ERROR
    assert "gen_ai.output.messages" not in interrupted[0].attributes


@pytest.mark.parametrize(
    ("failure", "expected_error"),
    [
        pytest.param("error", "RuntimeError", id="runtime-error"),
        pytest.param("cancel", "CancelledError", id="cancellation"),
    ],
)
@pytest.mark.asyncio
async def test_generation_callback_preserves_partial_response_on_failure_or_cancellation(
    failure: str,
    expected_error: str,
    span_exporter,
    generation_callback: tuple[Any, Any],
) -> None:
    from opentelemetry.trace import StatusCode

    callback, _parent = generation_callback
    reached_cancellation_point = asyncio.Event() if failure == "cancel" else None
    model = _partial_response_model(reached_cancellation_point)

    async def consume_partial_stream() -> None:
        async for _message in model.astream("request", config={"callbacks": [callback]}):
            pass

    task = asyncio.create_task(consume_partial_stream())
    if reached_cancellation_point is not None:
        await asyncio.wait_for(reached_cancellation_point.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with pytest.raises(RuntimeError, match="partial generation failed"):
            await task

    generations = [
        span for span in span_exporter.get_finished_spans() if span.name == f"chat {_MODEL}"
    ]
    assert len(generations) == 1
    generation = generations[0]
    attributes = dict(generation.attributes)
    assert _generation_messages(generation) == [
        {
            "role": "assistant",
            "parts": [
                {"type": "reasoning", "content": "partial-reasoning"},
                {"type": "text", "content": "partial-text"},
                {
                    "type": "tool_call_chunk",
                    "id": "partial-call",
                    "name": "execute",
                    "args": '{"command":',
                    "index": 0,
                },
            ],
        }
    ]
    assert attributes["gen_ai.response.model"] == "observed-partial-model"
    assert attributes["gen_ai.response.id"] == "partial-response"
    assert attributes["gen_ai.usage.input_tokens"] == 0
    assert attributes["gen_ai.usage.output_tokens"] == 0
    assert attributes["gen_ai.usage.reasoning.output_tokens"] == 0
    assert attributes["error.type"] == expected_error
    assert generation.status.status_code == StatusCode.ERROR
