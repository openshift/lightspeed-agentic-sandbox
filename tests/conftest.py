"""Shared test fixtures."""

from __future__ import annotations

from collections.abc import AsyncGenerator

import pytest

from lightspeed_agent_core.execution_types import (
    ProviderEvent,
    ProviderQueryOptions,
    ResultEvent,
)
from lightspeed_agent_core.executor import AgentExecutor


class MockExecutor(AgentExecutor):
    """Executor that yields a configurable sequence of events."""

    captures_native_tool_spans = False

    def __init__(self, events: list[ProviderEvent] | None = None) -> None:
        self._events = events or [
            ResultEvent(
                text='{"success": true, "summary": "mock result"}',
                input_tokens=100,
                output_tokens=50,
            ),
        ]

    async def streaming_query(
        self, *, request: ProviderQueryOptions, streaming: bool = True
    ) -> AsyncGenerator[ProviderEvent, None]:
        del request, streaming
        for event in self._events:
            yield event


@pytest.fixture
def mock_executor() -> MockExecutor:
    return MockExecutor()
