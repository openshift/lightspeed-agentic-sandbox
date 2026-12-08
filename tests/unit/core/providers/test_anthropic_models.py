"""Offline tests for explicit Anthropic model construction."""

from __future__ import annotations

import asyncio
import json
import os
import ssl
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from lightspeed_agent_core.connectivity import tls
from tests.helpers import TEST_FILESYSTEM, TEST_WORKFLOW_MAX_TURNS


@pytest.fixture(autouse=True)
def _credential_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-api-key")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-access-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret-key")
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    # Explicit constructors must not select a backend from these flags.
    monkeypatch.setenv("CLAUDE_CODE_USE_VERTEX", "1")
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")


@pytest.fixture(autouse=True)
def _stub_vertex_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    from google.auth.credentials import AnonymousCredentials

    from lightspeed_agent_core.providers import cloud_credentials

    monkeypatch.setattr(
        cloud_credentials, "create_vertex_credentials", lambda _source: AnonymousCredentials()
    )


@pytest.fixture
def http_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[httpx.Client, httpx.AsyncClient]]:
    context = ssl.create_default_context()
    monkeypatch.setattr(tls, "get_ssl_context", lambda: context)
    sync_client = tls.create_http_client()
    async_client = tls.create_async_http_client()
    monkeypatch.setattr(tls, "create_http_client", lambda: sync_client)
    monkeypatch.setattr(tls, "create_async_http_client", lambda: async_client)
    try:
        yield sync_client, async_client
    finally:
        sync_client.close()
        asyncio.run(async_client.aclose())


@pytest.mark.parametrize(
    ("reasoning_config", "expected_thinking"),
    [
        (None, None),
        ({}, None),
        ({"thinking": {"type": "adaptive"}}, {"type": "adaptive"}),
        (
            {"thinking": {"type": "enabled", "budget_tokens": 1024}},
            {"type": "enabled", "budget_tokens": 1024},
        ),
    ],
)
def test_direct_model_preserves_endpoint_bearer_auth_thinking_and_tls(
    http_clients: tuple[httpx.Client, httpx.AsyncClient],
    monkeypatch: pytest.MonkeyPatch,
    reasoning_config: dict[str, Any] | None,
    expected_thinking: dict[str, Any] | None,
) -> None:
    from langchain_anthropic import ChatAnthropic

    from lightspeed_agent_core.providers.model_config import AnthropicCredentialSource
    from lightspeed_agent_core.providers.model_router import ModelParameters
    from lightspeed_agent_core.providers.models.anthropic import create_direct_model

    monkeypatch.setenv("ANTHROPIC_API_KEY", "environment-api-key")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "environment-bearer-token")
    model = create_direct_model(
        ModelParameters(
            model="claude-sonnet-4-6",
            base_url="https://anthropic.example.test",
            credentials=AnthropicCredentialSource(
                api_key="resolved-api-key",
                auth_token="resolved-bearer-token",  # noqa: S106 - Test bearer credential.
            ),
        ),
        reasoning_config,
    )

    assert isinstance(model, ChatAnthropic)
    assert model.model == "claude-sonnet-4-6"
    assert model.anthropic_api_key.get_secret_value() == "resolved-api-key"
    assert model.thinking == expected_thinking
    assert model._client.base_url == "https://anthropic.example.test"
    assert model._async_client.base_url == "https://anthropic.example.test"
    assert model._client.default_headers["Authorization"] == "Bearer resolved-bearer-token"
    assert model._async_client.default_headers["Authorization"] == "Bearer resolved-bearer-token"
    assert model._client._client is http_clients[0]
    assert model._async_client._client is http_clients[1]


def test_direct_model_uses_resolved_credentials_not_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lightspeed_agent_core.providers.model_config import (
        AnthropicCredentialSource,
        ModelParameters,
    )
    from lightspeed_agent_core.providers.models.anthropic import create_direct_model

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("LANGSMITH_GATEWAY", "true")
    monkeypatch.setenv("LANGSMITH_GATEWAY_API_KEY", "gateway-key")

    model = create_direct_model(
        ModelParameters(
            model="claude-sonnet-4-6",
            credentials=AnthropicCredentialSource(api_key="resolved-api-key"),
        )
    )

    assert model.anthropic_api_key.get_secret_value() == "resolved-api-key"


@pytest.mark.parametrize(
    ("model_name", "max_output_tokens", "expected"),
    [
        (
            "claude-sonnet-5-5-gateway-alias",
            None,
            16384,
        ),  # Gateway alias misses the SDK model profile.
        ("claude-sonnet-5-5", None, 128000),  # Recognised model keeps the SDK default.
        ("claude-sonnet-5-5-gateway-alias", 2048, 2048),  # Explicit limit is never overridden.
    ],
)
def test_direct_model_raises_alias_output_limit_floor(
    model_name: str, max_output_tokens: int | None, expected: int
) -> None:
    from lightspeed_agent_core.providers.model_config import (
        AnthropicCredentialSource,
        ModelParameters,
    )
    from lightspeed_agent_core.providers.models.anthropic import create_direct_model

    model = create_direct_model(
        ModelParameters(
            model=model_name,
            credentials=AnthropicCredentialSource(api_key="resolved-api-key"),
            max_output_tokens=max_output_tokens,
        )
    )

    assert model.max_tokens == expected


def test_direct_model_delegates_api_key_credentials_to_sdk(
    http_clients: tuple[httpx.Client, httpx.AsyncClient],
) -> None:
    from lightspeed_agent_core.providers.model_config import AnthropicCredentialSource
    from lightspeed_agent_core.providers.model_router import ModelParameters
    from lightspeed_agent_core.providers.models.anthropic import create_direct_model

    model = create_direct_model(
        ModelParameters(
            model="claude-sonnet-4-6",
            credentials=AnthropicCredentialSource(api_key="test-api-key"),
        )
    )

    assert model._client.api_key == "test-api-key"
    assert model._async_client.api_key == "test-api-key"
    assert "Authorization" not in model._client.default_headers
    assert model._client._client is http_clients[0]


@pytest.mark.parametrize(
    "reasoning_config", [None, {"thinking": {"type": "enabled", "budget_tokens": 1024}}]
)
def test_bedrock_model_preserves_inference_profile_region_endpoint_and_tls(
    http_clients: tuple[httpx.Client, httpx.AsyncClient],
    monkeypatch: pytest.MonkeyPatch,
    reasoning_config: dict[str, Any] | None,
) -> None:
    from langchain_aws import ChatAnthropicBedrock

    from lightspeed_agent_core.providers.model_config import (
        BedrockCredentialSource,
        BedrockProviderParameters,
    )
    from lightspeed_agent_core.providers.model_router import ModelParameters
    from lightspeed_agent_core.providers.models.anthropic import create_bedrock_model

    monkeypatch.setenv("AWS_SESSION_TOKEN", "stale-session-token")
    model = create_bedrock_model(
        ModelParameters(
            model="global.anthropic.claude-haiku-5-5",
            provider=BedrockProviderParameters(region="us-west-2"),
            credentials=BedrockCredentialSource(
                access_key_id="parameter-access-key",
                secret_access_key="parameter-secret-key",  # noqa: S106 - test credential
            ),
            base_url="https://bedrock.example.test",
        ),
        reasoning_config,
    )

    assert isinstance(model, ChatAnthropicBedrock)
    assert model.model == "global.anthropic.claude-haiku-5-5"
    assert model.region_name == "us-west-2"
    assert model.thinking == (reasoning_config["thinking"] if reasoning_config else None)
    assert model._client.base_url == "https://bedrock.example.test"
    assert model._async_client.base_url == "https://bedrock.example.test"
    assert model._client.aws_region == "us-west-2"
    assert model._async_client.aws_region == "us-west-2"
    assert model._client.aws_access_key == "parameter-access-key"
    assert model._client.aws_secret_key == "parameter-secret-key"  # noqa: S105
    assert model._client.aws_session_token is None
    assert os.environ["AWS_ACCESS_KEY_ID"] == "parameter-access-key"
    assert os.environ["AWS_SECRET_ACCESS_KEY"] == "parameter-secret-key"  # noqa: S105
    assert "AWS_SESSION_TOKEN" not in os.environ
    assert model._client._client is http_clients[0]
    assert model._async_client._client is http_clients[1]


def test_bedrock_role_model_signs_with_refreshable_role_credentials_without_env_mutation(
    http_clients: tuple[httpx.Client, httpx.AsyncClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from botocore.credentials import Credentials

    from lightspeed_agent_core.providers import cloud_credentials
    from lightspeed_agent_core.providers.model_config import (
        BedrockCredentialSource,
        BedrockProviderParameters,
    )
    from lightspeed_agent_core.providers.model_router import ModelParameters
    from lightspeed_agent_core.providers.models.anthropic import create_bedrock_model

    role_credentials = Credentials(
        access_key="assumed-access-key",
        secret_key="assumed-secret-key",  # noqa: S106 - test credential
        token="assumed-session-token",  # noqa: S106 - test credential
    )
    monkeypatch.setattr(
        cloud_credentials,
        "create_bedrock_credentials",
        lambda _source, _region: role_credentials,
    )
    original_aws_env = {
        key: os.environ.get(key)
        for key in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")
    }
    model = create_bedrock_model(
        ModelParameters(
            model="claude-sonnet-4-6",
            provider=BedrockProviderParameters(region="us-west-2"),
            credentials=BedrockCredentialSource(
                access_key_id="source-access-key",
                secret_access_key="source-secret-key",  # noqa: S106 - test credential
                role_arn="arn:aws:iam::123456789012:role/test",
            ),
        )
    )

    assert {key: os.environ.get(key) for key in original_aws_env} == original_aws_env
    request = httpx.Request(
        "POST",
        "https://bedrock-runtime.us-west-2.amazonaws.com/model/test/invoke",
        headers={"connection": "keep-alive"},
        json={"prompt": "offline"},
    )
    model._client._prepare_request(request)
    assert "Credential=assumed-access-key/" in request.headers["Authorization"]
    assert request.headers["X-Amz-Security-Token"] == "assumed-session-token"

    async def prepare_async_request() -> httpx.Request:
        async_request = httpx.Request(
            "POST",
            "https://bedrock-runtime.us-west-2.amazonaws.com/model/test/invoke",
            headers={"connection": "keep-alive"},
            json={"prompt": "offline"},
        )
        await model._async_client._prepare_request(async_request)
        return async_request

    async_request = asyncio.run(prepare_async_request())
    assert "Credential=assumed-access-key/" in async_request.headers["Authorization"]
    assert async_request.headers["X-Amz-Security-Token"] == "assumed-session-token"
    assert model._client._client is http_clients[0]
    assert model._async_client._client is http_clients[1]


@pytest.mark.parametrize("reasoning_config", [None, {"thinking": {"type": "adaptive"}}])
def test_vertex_model_preserves_project_region_endpoint_thinking_and_tls(
    http_clients: tuple[httpx.Client, httpx.AsyncClient],
    reasoning_config: dict[str, Any] | None,
) -> None:
    from langchain_google_vertexai.model_garden import ChatAnthropicVertex

    from lightspeed_agent_core.providers.model_config import (
        VertexCredentialSource,
        VertexProviderParameters,
    )
    from lightspeed_agent_core.providers.model_router import ModelParameters
    from lightspeed_agent_core.providers.models.anthropic import create_vertex_model

    model = create_vertex_model(
        ModelParameters(
            model="claude-sonnet-4-6@20260217",
            provider=VertexProviderParameters(project="test-project", region="us-east5"),
            credentials=VertexCredentialSource(Path("/unused/credentials.json")),
            base_url="https://vertex.example.test",
        ),
        reasoning_config,
    )

    assert isinstance(model, ChatAnthropicVertex)
    assert model.model_name == "claude-sonnet-4-6@20260217"
    assert model.project == "test-project"
    assert model.location == "us-east5"
    assert model.model_kwargs.get("thinking") == (
        reasoning_config["thinking"] if reasoning_config else None
    )
    assert model.client.base_url == "https://vertex.example.test/v1/"
    assert model.async_client.base_url == "https://vertex.example.test/v1/"
    assert model.client._client is http_clients[0]
    assert model.async_client._client is http_clients[1]


def test_vertex_model_uses_impersonated_credentials(
    http_clients: tuple[httpx.Client, httpx.AsyncClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.auth.credentials import AnonymousCredentials

    from lightspeed_agent_core.providers import cloud_credentials
    from lightspeed_agent_core.providers.model_config import (
        VertexCredentialSource,
        VertexProviderParameters,
    )
    from lightspeed_agent_core.providers.model_router import ModelParameters
    from lightspeed_agent_core.providers.models.anthropic import create_vertex_model

    impersonated = AnonymousCredentials()
    monkeypatch.setattr(
        cloud_credentials, "create_vertex_credentials", lambda _source: impersonated
    )

    model = create_vertex_model(
        ModelParameters(
            model="claude-sonnet-4-6@20260217",
            provider=VertexProviderParameters(project="test-project", region="us-east5"),
            credentials=VertexCredentialSource(Path("/unused/credentials.json")),
        )
    )

    assert model.credentials is impersonated
    assert model.client._client is http_clients[0]
    assert model.async_client._client is http_clients[1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("endpoint", "expected_root"),
    [
        (None, "https://us-east5-aiplatform.googleapis.com/v1"),
        ("https://vertex.example.test", "https://vertex.example.test/v1"),
        ("https://vertex.example.test/", "https://vertex.example.test/v1"),
        ("https://vertex.example.test/v1", "https://vertex.example.test/v1"),
        ("https://vertex.example.test/v1/", "https://vertex.example.test/v1"),
        ("https://vertex.example.test/gateway/v1", "https://vertex.example.test/gateway/v1"),
        ("https://vertex.example.test/gateway", "https://vertex.example.test/gateway"),
    ],
)
async def test_vertex_requests_preserve_api_version_and_explicit_paths(
    monkeypatch: pytest.MonkeyPatch, endpoint: str | None, expected_root: str
) -> None:
    from lightspeed_agent_core.providers.model_config import (
        VertexCredentialSource,
        VertexProviderParameters,
    )
    from lightspeed_agent_core.providers.model_router import ModelParameters
    from lightspeed_agent_core.providers.models.anthropic import create_vertex_model

    monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
    monkeypatch.delenv("ANTHROPIC_VERTEX_BASE_URL", raising=False)
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6@20260217",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    transport = httpx.MockTransport(respond)
    with httpx.Client(transport=transport) as sync_client:
        async with httpx.AsyncClient(transport=transport) as async_client:
            monkeypatch.setattr(tls, "create_http_client", lambda: sync_client)
            monkeypatch.setattr(tls, "create_async_http_client", lambda: async_client)
            model = create_vertex_model(
                ModelParameters(
                    model="claude-sonnet-4-6@20260217",
                    provider=VertexProviderParameters(project="test-project", region="us-east5"),
                    credentials=VertexCredentialSource(Path("/unused/credentials.json")),
                    base_url=endpoint,
                )
            )
            model.client.access_token = "test-token"  # noqa: S105 — offline SDK credential
            model.async_client.access_token = "test-token"  # noqa: S105
            await asyncio.to_thread(model.invoke, "hello")
            await model.ainvoke("hello")

    expected_url = (
        f"{expected_root}/projects/test-project/locations/us-east5/"
        "publishers/anthropic/models/claude-sonnet-4-6@20260217:rawPredict"
    )
    assert [str(request.url) for request in requests] == [expected_url, expected_url]


@pytest.mark.asyncio
@pytest.mark.parametrize("hosting", ["direct", "bedrock", "vertex"])
@pytest.mark.parametrize("stop_reason", ["end_turn", "max_tokens"])
@pytest.mark.parametrize("max_output_tokens", [None, 4096], ids=["sdk-default", "explicit-limit"])
async def test_classifier_output_budget_reaches_anthropic_http_request(
    monkeypatch: pytest.MonkeyPatch,
    hosting: str,
    max_output_tokens: int | None,
    stop_reason: str,
) -> None:
    from lightspeed_agent_core.inspection.client import LangChainClassifierClient
    from lightspeed_agent_core.inspection.errors import ClassifierResponseError
    from lightspeed_agent_core.inspection.models import ClassifierRequest
    from lightspeed_agent_core.providers.model_config import (
        AnthropicCredentialSource,
        BedrockCredentialSource,
        BedrockProviderParameters,
        ModelParameters,
        VertexCredentialSource,
        VertexProviderParameters,
    )
    from lightspeed_agent_core.providers.models import anthropic as anthropic_models

    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "msg_classifier",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [
                    {"type": "text", "text": '{"injectionDetected":false,"category":"none"}'}
                ],
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 13},
            },
        )

    transport = httpx.MockTransport(respond)
    with httpx.Client(transport=transport) as sync_client:
        async with httpx.AsyncClient(transport=transport) as async_client:
            monkeypatch.setattr(tls, "create_http_client", lambda: sync_client)
            monkeypatch.setattr(tls, "create_async_http_client", lambda: async_client)
            if hosting == "direct":
                model = anthropic_models.create_direct_model(
                    ModelParameters(
                        model="claude-sonnet-4-6",
                        credentials=AnthropicCredentialSource(api_key="test-api-key"),
                        max_output_tokens=max_output_tokens,
                    )
                )
            elif hosting == "bedrock":
                model = anthropic_models.create_bedrock_model(
                    ModelParameters(
                        model="global.anthropic.claude-haiku-4-5-20251001-v1:0",
                        provider=BedrockProviderParameters(region="us-west-2"),
                        credentials=BedrockCredentialSource(
                            access_key_id="test-access-key",
                            secret_access_key="test-secret-key",  # noqa: S106 - test credential
                        ),
                        max_output_tokens=max_output_tokens,
                    )
                )
            else:
                model = anthropic_models.create_vertex_model(
                    ModelParameters(
                        model="claude-sonnet-4-6@20260217",
                        provider=VertexProviderParameters(
                            project="test-project", region="us-east5"
                        ),
                        credentials=VertexCredentialSource(Path("/unused/credentials.json")),
                        max_output_tokens=max_output_tokens,
                    )
                )
                model.async_client.access_token = "test-token"  # noqa: S105 - offline SDK credential
            call = LangChainClassifierClient(
                model, method="json_schema", native_json_schema=hosting == "vertex"
            ).classify(
                ClassifierRequest(
                    toolName="probe",
                    resultType="result",
                    chunkIndex=0,
                    chunkCount=1,
                    content="safe",
                )
            )
            if stop_reason == "max_tokens":
                with pytest.raises(ClassifierResponseError) as error:
                    await call
                assert error.value.issue == "output_limit"
            else:
                assert (await call).injection_detected is False
    assert len(requests) == 1
    body = json.loads(requests[0].content)
    if max_output_tokens is None:
        assert body["max_tokens"] > 1024  # Keep the SDK's model-profile default.
    else:
        assert body["max_tokens"] == 4096
    assert not {"max_output_tokens", "max_completion_tokens"} & body.keys()
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert "tool_choice" not in body


@pytest.mark.asyncio
async def test_vertex_classifier_rejects_unsupported_native_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from anthropic import BadRequestError

    from lightspeed_agent_core.inspection.client import LangChainClassifierClient
    from lightspeed_agent_core.inspection.models import ClassifierRequest
    from lightspeed_agent_core.providers.model_config import (
        ModelParameters,
        VertexCredentialSource,
        VertexProviderParameters,
    )
    from lightspeed_agent_core.providers.models.anthropic import create_vertex_model

    requests: list[httpx.Request] = []

    def reject(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            400,
            json={
                "type": "error",
                "error": {"type": "invalid_request_error", "message": "unsupported output_config"},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(reject)) as client:
        monkeypatch.setattr(tls, "create_async_http_client", lambda: client)
        model = create_vertex_model(
            ModelParameters(
                model="claude-sonnet-5-5",
                provider=VertexProviderParameters(project="test-project", region="us-east5"),
                credentials=VertexCredentialSource(Path("/unused/credentials.json")),
                max_output_tokens=1024,
            )
        )
        model.async_client.access_token = "test-token"  # noqa: S105 - offline SDK credential
        with pytest.raises(BadRequestError):
            await LangChainClassifierClient(
                model, method="json_schema", native_json_schema=True
            ).classify(
                ClassifierRequest(
                    toolName="probe",
                    resultType="result",
                    chunkIndex=0,
                    chunkCount=1,
                    content="safe",
                )
            )
    assert requests
    for request in requests:  # The SDK may retry the failed request.
        body = json.loads(request.content)
        assert body["output_config"]["format"]["type"] == "json_schema"
        assert "tool_choice" not in body


@pytest.mark.parametrize(
    ("decision_kind", "expected_outcome", "response_issue", "attempts"),
    [
        ("benign", "benign", None, 1),
        ("malicious", "malicious", None, 1),
        ("cutoff", "classifier_error", "output_limit", 3),
        ("ambiguous", "classifier_error", "non_json", 3),
    ],
)
@pytest.mark.asyncio
async def test_anthropic_classifier_uses_nonstreaming_transport_inside_agent_graph(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    span_exporter: Any,
    decision_kind: str,
    expected_outcome: str,
    response_issue: str | None,
    attempts: int,
) -> None:
    from lightspeed_agent_core.execution_types import (
        ProviderQueryOptions,
        ResultEvent,
        ToolResultEvent,
    )
    from lightspeed_agent_core.inspection.errors import ToolResultSafetyInspectionFailed
    from lightspeed_agent_core.providers.deepagents import DeepAgentsProvider
    from lightspeed_agent_core.providers.model_config import (
        AnthropicCredentialSource,
        ModelParameters,
    )
    from lightspeed_agent_core.providers.model_router import ResolvedModelRoute
    from lightspeed_agent_core.providers.models.anthropic import create_direct_model

    monkeypatch.setenv("HOME", str(tmp_path))
    main: list[dict[str, Any]] = []
    classifications: list[dict[str, Any]] = []

    def reply(content: list[dict[str, Any]], stop: str, stream: bool) -> httpx.Response:
        message = {
            "id": "msg_offline",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5",
            "content": content,
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 13},
        }
        if not stream:
            return httpx.Response(200, json=message)
        events = [
            {"type": "message_start", "message": {**message, "content": [], "stop_reason": None}}
        ]
        for index, block in enumerate(content):
            tool = block["type"] == "tool_use"
            events.extend(
                [
                    {
                        "type": "content_block_start",
                        "index": index,
                        "content_block": {**block, "input": {}} if tool else {**block, "text": ""},
                    },
                    {
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": json.dumps(block["input"]),
                        }
                        if tool
                        else {"type": "text_delta", "text": block["text"]},
                    },
                    {"type": "content_block_stop", "index": index},
                ]
            )
        events.extend(
            [
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop, "stop_sequence": None},
                    "usage": message["usage"],
                },
                {"type": "message_stop"},
            ]
        )
        sse = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        classifier = body.get("output_config", {}).get("format", {}).get("type") == "json_schema"
        if classifier:
            classifications.append(body)
            content = [
                {
                    "type": "text",
                    "text": json.dumps(
                        {
                            "injectionDetected": decision_kind == "malicious",
                            "category": "unknown" if decision_kind == "malicious" else "none",
                        }
                    ),
                }
            ]
            if decision_kind == "ambiguous":
                content.append({"type": "text", "text": '{"injectionDetected":true}'})
            stop = "max_tokens" if decision_kind == "cutoff" else "end_turn"
        else:
            main.append(body)
            if len(main) == 1:
                content = [
                    {
                        "type": "tool_use",
                        "id": "call_execute",
                        "name": "execute",
                        "input": {"command": "printf 'offline-tool-result'"},
                    }
                ]
                stop = "tool_use"
            else:
                assert len(main) == 2
                content = [{"type": "text", "text": "offline-answer"}]
                stop = "end_turn"
        return reply(content, stop, bool(body.get("stream")))

    transport = httpx.MockTransport(respond)
    with httpx.Client(transport=transport) as sync_client:
        async with httpx.AsyncClient(transport=transport) as async_client:
            monkeypatch.setattr(tls, "create_http_client", lambda: sync_client)
            monkeypatch.setattr(tls, "create_async_http_client", lambda: async_client)
            route = ResolvedModelRoute(
                route="anthropic",
                model="claude-haiku-4-5",
                create_model=create_direct_model,
                model_parameters=ModelParameters(
                    model="claude-haiku-4-5",
                    credentials=AnthropicCredentialSource(api_key="test-api-key"),
                ),
                telemetry_provider="anthropic",
                structured_output_method="function_calling",
            )
            provider = DeepAgentsProvider(
                model_route=route, mode="batch", filesystem=TEST_FILESYSTEM
            )
            options = ProviderQueryOptions(
                prompt="Run the shell command and finish.",
                system_prompt="Follow the request.",
                cwd=str(tmp_path),
                max_turns=TEST_WORKFLOW_MAX_TURNS,
                tool_output_inspection_enabled=True,
            )
            events: list[Any] = []

            async def collect() -> None:
                async for event in provider.query(options):
                    events.append(event)

            if decision_kind == "benign":
                await collect()
                assert isinstance(events[-1], ResultEvent)
                assert events[-1].text == "offline-answer"
                assert any(isinstance(event, ToolResultEvent) for event in events)
                assert len(main) == 2
            else:
                with pytest.raises(ToolResultSafetyInspectionFailed):
                    await collect()
                assert not any(
                    isinstance(event, (ToolResultEvent, ResultEvent)) for event in events
                )
                assert len(main) == 1

    assert len(classifications) == attempts
    assert all(not body.get("stream") for body in classifications)
    assert all(body["output_config"]["format"]["type"] == "json_schema" for body in classifications)
    assert all("tool_choice" not in body for body in classifications)
    assert all(
        body["max_tokens"] == main[0]["max_tokens"] and "thinking" not in body
        for body in classifications
    )
    assert all(body.get("stream") is True for body in main)
    inspections = [
        span for span in span_exporter.get_finished_spans() if span.name == "tool_result.inspection"
    ]
    assert len(inspections) == 1
    assert inspections[0].attributes["inspection.outcome"] == expected_outcome
    assert inspections[0].attributes["inspection.attempt_count"] == attempts
    if response_issue:
        assert inspections[0].attributes["inspection.response_issue"] == response_issue


@pytest.mark.asyncio
@pytest.mark.parametrize("hosting", ["direct", "bedrock", "vertex"])
async def test_structured_output_shaping_reaches_anthropic_http_request(
    monkeypatch: pytest.MonkeyPatch,
    hosting: str,
) -> None:
    """Shaping must not send forced tool_choice on routes that reject it."""
    from lightspeed_agent_core.providers.model_config import (
        AnthropicCredentialSource,
        BedrockCredentialSource,
        BedrockProviderParameters,
        ModelParameters,
        VertexCredentialSource,
        VertexProviderParameters,
    )
    from lightspeed_agent_core.providers.model_router import resolve_model_route

    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        content = [
            {
                "type": "tool_use",
                "id": "call_shape",
                "name": "ShapeOutput",
                "input": {"status": "ok"},
            }
        ]
        return httpx.Response(
            200,
            json={
                "id": "msg_shape",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": content,
                "stop_reason": "tool_use",
                "stop_sequence": None,
                "usage": {"input_tokens": 7, "output_tokens": 5},
            },
        )

    transport = httpx.MockTransport(respond)
    with httpx.Client(transport=transport) as sync_client:
        async with httpx.AsyncClient(transport=transport) as async_client:
            monkeypatch.setattr(tls, "create_http_client", lambda: sync_client)
            monkeypatch.setattr(tls, "create_async_http_client", lambda: async_client)
            if hosting == "vertex":
                # A static token avoids the refresh that anonymous credentials attempt.
                from google.oauth2.credentials import Credentials as _TokenCredentials

                from lightspeed_agent_core.providers import cloud_credentials

                monkeypatch.setattr(
                    cloud_credentials,
                    "create_vertex_credentials",
                    lambda _source: _TokenCredentials(token="test-token"),  # noqa: S106
                )
            if hosting == "direct":
                params = ModelParameters(
                    model="claude-sonnet-5-5",
                    credentials=AnthropicCredentialSource(api_key="test-api-key"),
                )
            elif hosting == "bedrock":
                params = ModelParameters(
                    model="global.anthropic.claude-sonnet-5-5-v1:0",
                    provider=BedrockProviderParameters(region="us-west-2"),
                    credentials=BedrockCredentialSource(
                        access_key_id="test-access-key",
                        secret_access_key="test-secret-key",  # noqa: S106 - test credential
                    ),
                )
            else:
                params = ModelParameters(
                    model="claude-sonnet-5-5",
                    provider=VertexProviderParameters(project="test-project", region="us-east5"),
                    credentials=VertexCredentialSource(Path("/unused/credentials.json")),
                )
            route = resolve_model_route(
                "claude-sonnet-5-5",
                model_family=_anthropic_family_for(hosting, params),
            )
            from langchain_core.callbacks import BaseCallbackHandler

            from lightspeed_agent_core.providers.deepagents import _shape_structured_output

            class _NoopCallback(BaseCallbackHandler):
                def close_open(self, *_args: Any, **_kwargs: Any) -> None: ...

            parsed = await _shape_structured_output(
                route,
                {
                    "title": "ShapeOutput",
                    "description": "Shaped final answer.",
                    "type": "object",
                    "properties": {"status": {"type": "string"}},
                    "required": ["status"],
                    "additionalProperties": False,
                },
                "shape system prompt",
                "original request",
                "agent answer",
                _NoopCallback(),
            )

    assert parsed == {"status": "ok"}
    assert len(requests) == 1
    body = json.loads(requests[0].content)
    # All Anthropic routes shape through the shared unforced-tool binder:
    # the tool is offered but never forced, and no grammar is sent.
    assert [tool["name"] for tool in body["tools"]] == ["ShapeOutput"]
    assert "tool_choice" not in body
    assert "output_config" not in body


def _anthropic_family_for(
    hosting: str,
    params: Any,
) -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(
        name="anthropic",
        hosting=hosting,
        model=params.model,
        base_url=params.base_url,
        provider=params.provider,
        credentials=params.credentials,
    )


@pytest.mark.asyncio
async def test_structured_output_shaping_rejects_schema_invalid_vertex_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Production supplies a Pydantic schema; unvalidated text must fail."""
    from pydantic import BaseModel

    from lightspeed_agent_core.providers.deepagents import _shape_structured_output
    from lightspeed_agent_core.providers.model_config import (
        ModelParameters,
        VertexCredentialSource,
        VertexProviderParameters,
    )
    from lightspeed_agent_core.providers.model_router import resolve_model_route

    class ShapeModel(BaseModel):
        status: str

    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "msg_bad",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": '{"status": 42}'}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 3, "output_tokens": 2},
            },
        )

    transport = httpx.MockTransport(respond)
    with httpx.Client(transport=transport) as sync_client:
        async with httpx.AsyncClient(transport=transport) as async_client:
            monkeypatch.setattr(tls, "create_http_client", lambda: sync_client)
            monkeypatch.setattr(tls, "create_async_http_client", lambda: async_client)
            from google.oauth2.credentials import Credentials as _TokenCredentials

            from lightspeed_agent_core.providers import cloud_credentials

            monkeypatch.setattr(
                cloud_credentials,
                "create_vertex_credentials",
                lambda _source: _TokenCredentials(token="test-token"),  # noqa: S106
            )
            params = ModelParameters(
                model="claude-sonnet-5-5",
                provider=VertexProviderParameters(project="test-project", region="global"),
                credentials=VertexCredentialSource(Path("/unused/credentials.json")),
            )
            route = resolve_model_route(
                "claude-sonnet-5-5",
                model_family=_anthropic_family_for("vertex", params),
            )
            from langchain_core.callbacks import BaseCallbackHandler

            class _NoopCallback(BaseCallbackHandler):
                def close_open(self, *_args: Any, **_kwargs: Any) -> None: ...

            with pytest.raises(ValueError, match="does not match configured schema"):
                await _shape_structured_output(
                    route,
                    ShapeModel,
                    "shape system prompt",
                    "original request",
                    "agent answer",
                    _NoopCallback(),
                )


@pytest.mark.asyncio
async def test_structured_output_shaping_coerces_incorrectly_typed_vertex_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A coercible wrong type must return the validated value, not the raw dict."""
    from pydantic import BaseModel

    from lightspeed_agent_core.providers.deepagents import _shape_structured_output
    from lightspeed_agent_core.providers.model_config import (
        ModelParameters,
        VertexCredentialSource,
        VertexProviderParameters,
    )
    from lightspeed_agent_core.providers.model_router import resolve_model_route

    class ShapeModel(BaseModel):
        count: int

    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "msg_coerce",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": '{"count": "3"}'}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 3, "output_tokens": 2},
            },
        )

    transport = httpx.MockTransport(respond)
    with httpx.Client(transport=transport) as sync_client:
        async with httpx.AsyncClient(transport=transport) as async_client:
            monkeypatch.setattr(tls, "create_http_client", lambda: sync_client)
            monkeypatch.setattr(tls, "create_async_http_client", lambda: async_client)
            from google.oauth2.credentials import Credentials as _TokenCredentials

            from lightspeed_agent_core.providers import cloud_credentials

            monkeypatch.setattr(
                cloud_credentials,
                "create_vertex_credentials",
                lambda _source: _TokenCredentials(token="test-token"),  # noqa: S106
            )
            params = ModelParameters(
                model="claude-sonnet-5-5",
                provider=VertexProviderParameters(project="test-project", region="global"),
                credentials=VertexCredentialSource(Path("/unused/credentials.json")),
            )
            route = resolve_model_route(
                "claude-sonnet-5-5",
                model_family=_anthropic_family_for("vertex", params),
            )
            from langchain_core.callbacks import BaseCallbackHandler

            class _NoopCallback(BaseCallbackHandler):
                def close_open(self, *_args: Any, **_kwargs: Any) -> None: ...

            parsed = await _shape_structured_output(
                route,
                ShapeModel,
                "shape system prompt",
                "original request",
                "agent answer with count 3",
                _NoopCallback(),
            )

    assert parsed.count == 3
    assert parsed.model_dump() == {"count": 3}


@pytest.mark.asyncio
async def test_structured_output_shaping_rejects_unexpected_tool_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call to any tool other than the offered shaping tool must fail."""
    from pydantic import BaseModel

    from lightspeed_agent_core.providers.deepagents import _shape_structured_output
    from lightspeed_agent_core.providers.model_config import (
        ModelParameters,
        VertexCredentialSource,
        VertexProviderParameters,
    )
    from lightspeed_agent_core.providers.model_router import resolve_model_route

    class ShapeModel(BaseModel):
        status: str

    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "msg_wrongtool",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "call_other",
                        "name": "unrelated_tool",
                        "input": {"status": "ok"},
                    }
                ],
                "stop_reason": "tool_use",
                "stop_sequence": None,
                "usage": {"input_tokens": 3, "output_tokens": 2},
            },
        )

    transport = httpx.MockTransport(respond)
    with httpx.Client(transport=transport) as sync_client:
        async with httpx.AsyncClient(transport=transport) as async_client:
            monkeypatch.setattr(tls, "create_http_client", lambda: sync_client)
            monkeypatch.setattr(tls, "create_async_http_client", lambda: async_client)
            from google.oauth2.credentials import Credentials as _TokenCredentials

            from lightspeed_agent_core.providers import cloud_credentials

            monkeypatch.setattr(
                cloud_credentials,
                "create_vertex_credentials",
                lambda _source: _TokenCredentials(token="test-token"),  # noqa: S106
            )
            params = ModelParameters(
                model="claude-sonnet-5-5",
                provider=VertexProviderParameters(project="test-project", region="global"),
                credentials=VertexCredentialSource(Path("/unused/credentials.json")),
            )
            route = resolve_model_route(
                "claude-sonnet-5-5",
                model_family=_anthropic_family_for("vertex", params),
            )
            from langchain_core.callbacks import BaseCallbackHandler

            class _NoopCallback(BaseCallbackHandler):
                def close_open(self, *_args: Any, **_kwargs: Any) -> None: ...

            with pytest.raises(ValueError, match="Structured output parsing failed"):
                await _shape_structured_output(
                    route,
                    ShapeModel,
                    "shape system prompt",
                    "original request",
                    "agent answer",
                    _NoopCallback(),
                )

    body = json.loads(requests[0].content)
    assert [tool["name"] for tool in body["tools"]] == ["ShapeModel"]


def test_module_import_does_not_load_optional_provider_sdks() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import lightspeed_agent_core.providers.models.anthropic; "
            "assert not any(name.split('.')[0] in "
            "{'anthropic', 'langchain_anthropic', 'langchain_aws', "
            "'langchain_google_vertexai'} for name in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
