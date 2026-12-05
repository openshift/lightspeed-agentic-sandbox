"""Public execution interface for the shared DeepAgents core."""

from __future__ import annotations

from contextlib import aclosing
from typing import TYPE_CHECKING

from lightspeed_agent_core.execution_types import ExecutionMode as ExecutionMode
from lightspeed_agent_core.execution_types import ResultEvent
from lightspeed_agent_core.providers.deepagents import DeepAgentsProvider
from lightspeed_agent_core.providers.model_router import resolve_model_route

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable

    from lightspeed_agent_core.execution_types import (
        ProviderEvent,
        ProviderQueryOptions,
    )
    from lightspeed_agent_core.providers.deepagents import DeepAgentsFilesystemPolicy
    from lightspeed_agent_core.providers.model_config import ResolvedModelFamily
    from lightspeed_agent_core.providers.model_router import ResolvedModelRoute


class MissingResultError(RuntimeError):
    """The provider stream ended without a terminal result."""


class AgentExecutor:
    """Execute agent requests independently of chat and batch transports."""

    def __init__(
        self,
        *,
        mode: ExecutionMode,
        filesystem: DeepAgentsFilesystemPolicy,
        model_family: ResolvedModelFamily | None = None,
        model_route: ResolvedModelRoute | None = None,
        tool_output_redaction_enabled: bool = True,
    ) -> None:
        """Configure execution from a model family or a host-validated route."""
        if model_route is None:
            if model_family is None:
                raise ValueError("Provide either model_family or model_route")
            model_route = resolve_model_route(model_family=model_family)
        elif model_family is not None:
            raise ValueError("Provide either model_family or model_route, not both")

        self._provider = DeepAgentsProvider(
            model_route=model_route,
            mode=mode,
            filesystem=filesystem,
            tool_output_redaction_enabled=tool_output_redaction_enabled,
        )
        self.captures_native_tool_spans = self._provider.captures_native_tool_spans

    def streaming_query(
        self, *, request: ProviderQueryOptions
    ) -> AsyncGenerator[ProviderEvent, None]:
        """Return the provider stream; callers own closing it if they stop early."""
        return self._provider.query(options=request)

    async def batch_query(
        self,
        *,
        request: ProviderQueryOptions,
        on_event: Callable[[ProviderEvent], None] | None = None,
    ) -> ResultEvent:
        """Collect the terminal result and optionally report each event in order."""
        result = None
        async with aclosing(self.streaming_query(request=request)) as stream:
            async for event in stream:
                if on_event is not None:
                    on_event(event)
                if isinstance(event, ResultEvent):
                    result = event
        if result is None:
            raise MissingResultError("Agent stream ended without a terminal result")
        return result
