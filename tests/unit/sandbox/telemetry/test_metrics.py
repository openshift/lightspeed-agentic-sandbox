"""Tests for gen_ai.* Prometheus metrics."""

from __future__ import annotations

import pytest
from prometheus_client import REGISTRY

from lightspeed_agent_core.execution_types import (
    ProviderQueryOptions,
    ResultEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from lightspeed_agent_core.providers.token_usage import InvocationUsage
from tests.conftest import MockExecutor
from tests.helpers import run_observed_query


def _sample(name: str, labels: dict[str, str]) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


async def _run(provider: MockExecutor) -> dict:
    return await run_observed_query(
        provider,
        request=ProviderQueryOptions(
            prompt="test",
            system_prompt="You are an AI agent.",
            max_turns=200,
            cwd="/workspace",
            usage=InvocationUsage(route_model="test-model"),
        ),
        model="test-model",
        timeout_seconds=300,
    )


@pytest.mark.asyncio
async def test_run_records_token_usage() -> None:
    provider = MockExecutor(
        events=[
            ResultEvent(
                text='{"success": true, "summary": "ok"}',
                input_tokens=100,
                output_tokens=50,
            ),
        ]
    )
    labels_in = {
        "gen_ai_token_type": "input",
        "gen_ai_request_model": "test-model",
        "gen_ai_provider_name": "deepagents",
        "gen_ai_operation_name": "chat",
    }
    labels_out = {
        "gen_ai_token_type": "output",
        "gen_ai_request_model": "test-model",
        "gen_ai_provider_name": "deepagents",
        "gen_ai_operation_name": "chat",
    }
    before_in_count = _sample("gen_ai_client_token_usage_count", labels_in)
    before_out_count = _sample("gen_ai_client_token_usage_count", labels_out)
    before_in_sum = _sample("gen_ai_client_token_usage_sum", labels_in)
    before_out_sum = _sample("gen_ai_client_token_usage_sum", labels_out)

    result = await _run(provider)
    assert result.output["success"] is True

    assert _sample("gen_ai_client_token_usage_count", labels_in) == before_in_count + 1
    assert _sample("gen_ai_client_token_usage_count", labels_out) == before_out_count + 1
    assert _sample("gen_ai_client_token_usage_sum", labels_in) == before_in_sum + 100
    assert _sample("gen_ai_client_token_usage_sum", labels_out) == before_out_sum + 50


@pytest.mark.asyncio
async def test_failed_run_records_observed_token_usage() -> None:
    from collections.abc import AsyncIterator

    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, LLMResult

    from lightspeed_agent_core.execution_types import ProviderEvent

    class FailingAfterCallProvider(MockExecutor):
        async def streaming_query(
            self, *, request: ProviderQueryOptions, streaming: bool = True
        ) -> AsyncIterator[ProviderEvent]:
            del streaming
            request.usage.on_llm_end(
                LLMResult(
                    generations=[
                        [
                            ChatGeneration(
                                message=AIMessage(
                                    content="partial",
                                    usage_metadata={
                                        "input_tokens": 120,
                                        "output_tokens": 15,
                                        "total_tokens": 135,
                                    },
                                    response_metadata={"model_name": "test-model"},
                                )
                            )
                        ]
                    ]
                )
            )
            raise ValueError("provider failure")
            yield  # pragma: no cover

    labels_in = {
        "gen_ai_token_type": "input",
        "gen_ai_request_model": "test-model",
        "gen_ai_provider_name": "deepagents",
        "gen_ai_operation_name": "chat",
    }
    labels_out = {**labels_in, "gen_ai_token_type": "output"}
    before_in_sum = _sample("gen_ai_client_token_usage_sum", labels_in)
    before_out_sum = _sample("gen_ai_client_token_usage_sum", labels_out)

    result = await _run(FailingAfterCallProvider())

    assert result.output["success"] is False
    assert _sample("gen_ai_client_token_usage_sum", labels_in) == before_in_sum + 120
    assert _sample("gen_ai_client_token_usage_sum", labels_out) == before_out_sum + 15


@pytest.mark.asyncio
async def test_run_records_operation_duration() -> None:
    labels = {
        "gen_ai_request_model": "test-model",
        "gen_ai_provider_name": "deepagents",
        "gen_ai_operation_name": "chat",
    }
    before_count = _sample("gen_ai_client_operation_duration_seconds_count", labels)
    before_sum = _sample("gen_ai_client_operation_duration_seconds_sum", labels)

    await _run(MockExecutor())

    assert _sample("gen_ai_client_operation_duration_seconds_count", labels) == before_count + 1
    delta = _sample("gen_ai_client_operation_duration_seconds_sum", labels) - before_sum
    assert delta > 0, "operation duration must be positive"


@pytest.mark.asyncio
async def test_run_records_tool_duration() -> None:
    events = [
        ToolCallEvent(name="bash", input="ls"),
        ToolResultEvent(output="file.txt"),
        ResultEvent(
            text='{"success": true, "summary": "done"}',
            input_tokens=10,
            output_tokens=5,
        ),
    ]
    labels = {"gen_ai_tool_name": "bash"}
    before_count = _sample("gen_ai_execute_tool_duration_seconds_count", labels)
    before_sum = _sample("gen_ai_execute_tool_duration_seconds_sum", labels)

    await _run(MockExecutor(events=events))

    assert _sample("gen_ai_execute_tool_duration_seconds_count", labels) == before_count + 1
    delta = _sample("gen_ai_execute_tool_duration_seconds_sum", labels) - before_sum
    assert delta > 0, "tool duration must be positive"


@pytest.mark.asyncio
async def test_empty_response_records_metrics() -> None:
    labels = {
        "gen_ai_request_model": "test-model",
        "gen_ai_provider_name": "deepagents",
        "gen_ai_operation_name": "chat",
    }
    before = _sample("gen_ai_client_operation_duration_seconds_count", labels)

    result = await _run(MockExecutor(events=[ResultEvent(text="")]))
    assert result.output["success"] is False

    assert _sample("gen_ai_client_operation_duration_seconds_count", labels) == before + 1


@pytest.mark.asyncio
async def test_zero_tokens_not_recorded() -> None:
    labels_in = {
        "gen_ai_token_type": "input",
        "gen_ai_request_model": "test-model",
        "gen_ai_provider_name": "deepagents",
        "gen_ai_operation_name": "chat",
    }
    before = _sample("gen_ai_client_token_usage_count", labels_in)

    await _run(MockExecutor(events=[ResultEvent(text="")]))

    assert _sample("gen_ai_client_token_usage_count", labels_in) == before
