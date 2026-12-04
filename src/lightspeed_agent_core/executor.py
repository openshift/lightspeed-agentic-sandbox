"""Public execution interface for the shared DeepAgents core."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from lightspeed_agent_core.execution_types import ResultEvent

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from lightspeed_agent_core.execution_types import (
        ProviderEvent,
        ProviderQueryOptions,
    )
    from lightspeed_agent_core.providers.model_config import ResolvedModelFamily

ExecutionMode = Literal["batch", "chat"]


class AgentExecutor:
    """Execute agent requests independently of chat and batch transports."""

    def __init__(self, model_family: ResolvedModelFamily, *, mode: ExecutionMode) -> None:
        """Resolve the model independently of mode and select an execution policy."""
        raise NotImplementedError

    def streaming_query(self, request: ProviderQueryOptions) -> AsyncIterator[ProviderEvent]:
        """Stream execution events, ending with a ResultEvent on success.

        Shape the final answer only if the request supplies a schema. If prior
        history was compacted, the terminal event carries its replacement.
        """
        raise NotImplementedError

    async def batch_query(self, request: ProviderQueryOptions) -> ResultEvent:
        """Return the same terminal ResultEvent emitted by streaming_query."""
        result = None
        async for event in self.streaming_query(request):
            if isinstance(event, ResultEvent):
                result = event
        if result is None:
            raise RuntimeError("Agent stream ended without a terminal result")
        return result
