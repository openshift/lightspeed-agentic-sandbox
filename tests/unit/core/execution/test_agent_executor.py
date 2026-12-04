"""Offline contract tests for the shared execution collector."""

from collections.abc import AsyncIterator

import pytest

from lightspeed_agent_core.execution_types import (
    ProviderEvent,
    ProviderQueryOptions,
    ResultEvent,
    TextDeltaEvent,
)
from lightspeed_agent_core.executor import AgentExecutor


class FakeExecutor(AgentExecutor):
    """Supply a scripted event stream without constructing a provider or model."""

    def __init__(self, events: list[ProviderEvent], error: Exception | None = None) -> None:
        self.events = events
        self.error = error

    async def streaming_query(self, request: ProviderQueryOptions) -> AsyncIterator[ProviderEvent]:
        self.request = request
        for event in self.events:
            yield event
        if self.error is not None:
            raise self.error


@pytest.fixture
def query() -> ProviderQueryOptions:
    return ProviderQueryOptions(prompt="query", system_prompt="", max_turns=1, cwd=".")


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
    assert await executor.batch_query(query) is result
    assert executor.request is query


@pytest.mark.asyncio
async def test_batch_propagates_stream_error(query: ProviderQueryOptions) -> None:
    error = RuntimeError("step limit reached")
    executor = FakeExecutor([TextDeltaEvent(text="partial")], error)
    with pytest.raises(RuntimeError) as raised:
        await executor.batch_query(query)
    assert raised.value is error


@pytest.mark.asyncio
async def test_batch_requires_terminal_result(query: ProviderQueryOptions) -> None:
    executor = FakeExecutor([TextDeltaEvent(text="partial")])
    with pytest.raises(RuntimeError, match="without a terminal result"):
        await executor.batch_query(query)
