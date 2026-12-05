"""Offline contract tests for the shared execution collector."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk

from lightspeed_agent_core.execution_types import (
    ExecutionMode,
    ProviderEvent,
    ProviderQueryOptions,
    ResultEvent,
    TextDeltaEvent,
)
from lightspeed_agent_core.executor import AgentExecutor
from lightspeed_agent_core.providers.model_config import ResolvedModelFamily
from tests.helpers import TEST_FILESYSTEM, make_model_route


@pytest.mark.parametrize("mode", ["batch", "chat"])
def test_constructor_routes_without_mode_and_forwards_policy(
    monkeypatch: pytest.MonkeyPatch, mode: ExecutionMode
) -> None:
    family = ResolvedModelFamily("openai", (), hosting="openai", model="test-model")
    model_factory = Mock()
    route = make_model_route(model_factory)
    resolver = Mock(return_value=route)
    provider_constructor = Mock()
    monkeypatch.setattr("lightspeed_agent_core.executor.resolve_model_route", resolver)
    monkeypatch.setattr("lightspeed_agent_core.executor.DeepAgentsProvider", provider_constructor)

    AgentExecutor(
        model_family=family,
        mode=mode,
        filesystem=TEST_FILESYSTEM,
        tool_output_redaction_enabled=False,
    )

    resolver.assert_called_once_with(model_family=family)
    provider_constructor.assert_called_once_with(
        model_route=route,
        mode=mode,
        filesystem=TEST_FILESYSTEM,
        tool_output_redaction_enabled=False,
    )
    model_factory.assert_not_called()


@pytest.mark.asyncio
async def test_validated_route_reuses_provider_stream(
    monkeypatch: pytest.MonkeyPatch, query: ProviderQueryOptions
) -> None:
    result = ResultEvent(text="answer")

    async def stream() -> AsyncGenerator[ProviderEvent, None]:
        yield TextDeltaEvent(text="answer")
        yield result

    route = make_model_route(Mock())
    provider = Mock(name="underlying provider", captures_native_tool_spans=True)
    provider.query.return_value = stream()
    constructor = Mock(return_value=provider)
    resolver = Mock(side_effect=AssertionError("route was already validated"))
    monkeypatch.setattr("lightspeed_agent_core.executor.DeepAgentsProvider", constructor)
    monkeypatch.setattr("lightspeed_agent_core.executor.resolve_model_route", resolver)

    executor = AgentExecutor(model_route=route, mode="batch", filesystem=TEST_FILESYSTEM)

    assert executor.captures_native_tool_spans is True
    assert [event async for event in executor.streaming_query(request=query)][-1] is result
    constructor.assert_called_once_with(
        model_route=route,
        mode="batch",
        filesystem=TEST_FILESYSTEM,
        tool_output_redaction_enabled=True,
    )
    resolver.assert_not_called()
    provider.query.assert_called_once_with(options=query)


def test_executor_rejects_invalid_mode() -> None:
    route = make_model_route(Mock())
    with pytest.raises(ValueError, match="Unsupported execution mode"):
        AgentExecutor(model_route=route, mode="typo", filesystem=TEST_FILESYSTEM)  # type: ignore[arg-type]


class FakeExecutor(AgentExecutor):
    """Supply a scripted event stream without constructing a provider or model."""

    def __init__(self, events: list[ProviderEvent], error: Exception | None = None) -> None:
        self.events = events
        self.error = error

    async def streaming_query(
        self, *, request: ProviderQueryOptions
    ) -> AsyncGenerator[ProviderEvent, None]:
        self.request = request
        for event in self.events:
            yield event
        if self.error is not None:
            raise self.error


@pytest.fixture
def query() -> ProviderQueryOptions:
    return ProviderQueryOptions(prompt="query", system_prompt="", max_turns=1, cwd=".")


def test_streaming_query_delegates_without_wrapping_stream(
    monkeypatch: pytest.MonkeyPatch, query: ProviderQueryOptions
) -> None:
    async def provider_stream() -> AsyncGenerator[ProviderEvent, None]:
        yield ResultEvent(text="answer")

    stream = provider_stream()
    provider = Mock()
    provider.query.return_value = stream
    monkeypatch.setattr(
        "lightspeed_agent_core.executor.DeepAgentsProvider", Mock(return_value=provider)
    )
    executor = AgentExecutor(
        model_family=ResolvedModelFamily("openai", (), hosting="openai", model="test-model"),
        mode="chat",
        filesystem=TEST_FILESYSTEM,
    )

    assert executor.streaming_query(request=query) is stream
    provider.query.assert_called_once_with(options=query)
    assert provider.query.call_args.kwargs["options"] is query


@pytest.mark.asyncio
async def test_batch_returns_stream_result_unchanged(query: ProviderQueryOptions) -> None:
    result = ResultEvent(
        text="answer",
        input_tokens=7,
        output_tokens=3,
        step_limit_recovered=True,
        compacted_history=(("earlier query", "summary"),),
    )
    executor = FakeExecutor([TextDeltaEvent(text="answer"), result])
    # Identity ensures the collector preserves all terminal metadata, not just text.
    assert await executor.batch_query(request=query) is result
    assert executor.request is query


@pytest.mark.asyncio
async def test_batch_propagates_stream_error(query: ProviderQueryOptions) -> None:
    error = RuntimeError("step limit reached")
    executor = FakeExecutor([TextDeltaEvent(text="partial")], error)
    with pytest.raises(RuntimeError) as raised:
        await executor.batch_query(request=query)
    assert raised.value is error


@pytest.mark.asyncio
async def test_batch_requires_terminal_result(query: ProviderQueryOptions) -> None:
    executor = FakeExecutor([TextDeltaEvent(text="partial")])
    with pytest.raises(RuntimeError, match="without a terminal result"):
        await executor.batch_query(request=query)


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect", [False, True], ids=["complete", "disconnect"])
async def test_chat_streams_before_completion_and_closes_model_client(
    tmp_path: Path, *, disconnect: bool
) -> None:
    release_model = asyncio.Event()
    client = Mock(aclose=AsyncMock())

    class PausedChatModel(FakeListChatModel):
        def bind_tools(self, *_args: Any, **_kwargs: Any) -> Any:
            return self

        async def _astream(
            self, *_args: Any, **_kwargs: Any
        ) -> AsyncGenerator[ChatGenerationChunk, None]:
            yield ChatGenerationChunk(message=AIMessageChunk(content="Hello"))
            await release_model.wait()
            yield ChatGenerationChunk(message=AIMessageChunk(content=" world"))

    model = PausedChatModel(responses=["unused"])
    model.__dict__["_async_client"] = client
    executor = AgentExecutor(
        model_route=make_model_route(Mock(return_value=model)),
        mode="chat",
        filesystem=TEST_FILESYSTEM,
    )
    request = ProviderQueryOptions(
        prompt="Say hello",
        system_prompt="Be brief.",
        cwd=str(tmp_path),
        max_turns=20,
        tool_output_inspection_enabled=False,
    )

    async with asyncio.timeout(5), aclosing(executor.streaming_query(request=request)) as stream:
        async for event in stream:
            if isinstance(event, TextDeltaEvent):
                assert event.text == "Hello"
                client.aclose.assert_not_awaited()
                break
            assert not isinstance(event, ResultEvent), "Expected text before the terminal result"
        else:
            pytest.fail("Chat did not stream text while the model was paused")

        if not disconnect:
            release_model.set()
            remaining = [event async for event in stream]
            assert [event.text for event in remaining if isinstance(event, TextDeltaEvent)] == [
                " world"
            ]
            assert isinstance(remaining[-1], ResultEvent)
            assert remaining[-1].text == "Hello world"
            assert sum(isinstance(event, ResultEvent) for event in remaining) == 1

    client.aclose.assert_awaited_once_with()
