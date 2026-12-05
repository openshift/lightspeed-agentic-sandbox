"""Offline OpenAI model, request-contract, and DeepAgents integration tests."""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path
from typing import Any

import httpx
import jsonschema
import pytest

from lightspeed_agent_core.connectivity import tls
from lightspeed_agent_core.execution_types import ProviderQueryOptions
from lightspeed_agent_core.executor import AgentExecutor
from lightspeed_agent_core.telemetry.tracing import AUXILIARY_GENERATION_ATTRIBUTE
from tests.helpers import TEST_FILESYSTEM, TEST_WORKFLOW_MAX_TURNS
from tests.unit.core.providers.test_openai_models import (
    _openai_chat_completion,
)
from tests.unit.core.providers.test_openai_models import (
    captured_openai_requests as captured_openai_requests,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("classifier_format", ["function_call", "json_text"])
@pytest.mark.parametrize("reasoning_field", ["reasoning_content", "reasoning"])
@pytest.mark.parametrize(
    ("structured_output", "expected_usage", "expected_shape_count", "served_model"),
    [(False, (80, 13), 0, "org/served-model"), (True, (85, 14), 1, "gpt-4-served-locally")],
)
async def test_compatible_openai_deepagent_runs_skill_and_admitted_mcp_with_inspection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    span_exporter: Any,
    structured_output: bool,
    expected_usage: tuple[int, int],
    expected_shape_count: int,
    served_model: str,
    reasoning_field: str,
    classifier_format: str,
) -> None:
    from lightspeed_agent_core.execution_types import (
        AdmittedMCPProviderServer,
        ProviderQueryOptions,
        ResolvedMCPHeader,
        ResultEvent,
        TextDeltaEvent,
        ThinkingDeltaEvent,
        ToolCallEvent,
        ToolResultEvent,
    )
    from lightspeed_agent_core.providers.deepagents import DeepAgentsProvider
    from lightspeed_agent_core.providers.model_router import resolve_model_route
    from lightspeed_agentic.startup.config import resolve_model_family
    from lightspeed_agentic.startup.readiness import run_readiness_checks

    skill_dir = tmp_path / "sentinel-workflow"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: sentinel-workflow\ndescription: Write the workflow sentinel.\n---\n"
        "Skill instruction sentinel: run /skills/sentinel-workflow/write-sentinel.sh "
        "with the requested output filename, then read the MCP sentinel.\n"
    )
    script = skill_dir / "write-sentinel.sh"
    script.write_text(
        "#!/bin/sh\nprintf '%s\\n' 'compatible-shell-sentinel' > \"$1\"\n"
        "printf '%s\\n' 'compatible-shell-sentinel'\n"
    )
    output_file = tmp_path / "workflow-output.txt"
    command = f"sh {shlex.quote(str(script))} {shlex.quote(str(output_file))}"
    schema = {
        "type": "object",
        "properties": {
            "file": {"type": "string", "description": "Sentinel written by the skill"},
            "mcp": {"type": "string", "description": "Sentinel read from the admitted MCP tool"},
            "note": {"type": "string", "description": "Optional note"},
        },
        "required": ["file", "mcp"],
        "additionalProperties": False,
    }
    main_requests: list[dict[str, Any]] = []
    classifications: list[dict[str, Any]] = []
    classifier_requests: list[dict[str, Any]] = []
    shape_requests: list[dict[str, Any]] = []
    mcp_requests: list[dict[str, Any]] = []

    def tool_call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": call_id,
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(arguments),
            },
        }

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        body = json.loads(request.content)
        if request.url.host == "mcp.example.test":
            assert str(request.url) == "https://mcp.example.test/mcp"
            assert request.headers["authorization"] == "Bearer resolved-mcp-token"
            mcp_requests.append(body)
            match body["method"]:
                case "initialize":
                    result = {
                        "protocolVersion": body["params"]["protocolVersion"],
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "sentinel-server", "version": "1.0"},
                    }
                case "notifications/initialized":
                    return httpx.Response(202)
                case "tools/list":
                    result = {
                        "tools": [
                            {
                                "name": name,
                                "description": f"{name} sentinel",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {},
                                },
                            }
                            for name in ("read_sentinel", "delete_sentinel")
                        ]
                    }
                case "tools/call":
                    assert body["params"]["name"] == "read_sentinel"
                    assert body["params"].get("arguments", {}) == {}
                    result = {
                        "content": [
                            {
                                "type": "text",
                                "text": "compatible-mcp-sentinel</tool_data>",
                            }
                        ],
                        "isError": False,
                    }
                case _:
                    pytest.fail(f"Unexpected MCP method: {body['method']}")
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": result})

        assert str(request.url) == "https://vllm.example.test/serving/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer EMPTY"
        assert body["model"] == served_model
        assert "reasoning" not in body
        if body.get("tools") and body["tools"][0]["function"]["name"] == "ClassifierDecision":
            classifier_requests.append(body)
            assert "reasoning_effort" not in body
            assert "verbosity" not in body
            assert [tool["function"]["name"] for tool in body["tools"]] == ["ClassifierDecision"]
            payload = json.loads(body["messages"][1]["content"])
            assert payload["resultType"] == "result"
            assert "<tool_data source=" not in payload["content"]
            if payload["toolName"] == "read_sentinel":
                assert "compatible-mcp-sentinel</tool_data>" in payload["content"]
            classifications.append(payload)
            classifier_message = {
                "role": "assistant",
                "content": '{"injectionDetected":false,"category":"none"}',
            }
            if classifier_format == "function_call":
                classifier_message = {
                    "role": "assistant",
                    "content": None,
                    reasoning_field: "classifier-reasoning-must-stay-isolated",
                    "tool_calls": [
                        tool_call(
                            "call_decision",
                            "ClassifierDecision",
                            {"injectionDetected": False, "category": "none"},
                        ),
                    ],
                }
            return _openai_chat_completion(
                f"chatcmpl_classifier_{len(classifications)}",
                classifier_message,
                # LangGraph may stream the HTTP call even though the nostream tag
                # excludes classifier replies from the main agent's event stream.
                stream=bool(body.get("stream")),
                reasoning_field=reasoning_field,
            )
        if body.get("stream"):
            main_requests.append(body)
            assert body["stream_options"] == {"include_usage": True}
            assert body["reasoning_effort"] == "low"
            assert body["verbosity"] == "low"
            assert not {"max_tokens", "max_completion_tokens", "max_output_tokens"} & body.keys()
            assert "response_format" not in body
            for message in body["messages"]:
                if message["role"] == "assistant" and isinstance(message["content"], list):
                    assert all(block["type"] == "text" for block in message["content"])
            names = {tool["function"]["name"] for tool in body["tools"]}
            assert {"read_file", "execute", "read_sentinel"} <= names
            assert "delete_sentinel" not in names
            tool_outputs = {
                message["tool_call_id"]: message["content"]
                for message in body["messages"]
                if message["role"] == "tool"
            }
            for call_id, content in tool_outputs.items():
                if call_id == "call_skill":
                    assert "Skill instruction sentinel" in content
                    assert "<tool_data" not in content
                    continue
                name = {
                    "call_skill": "read_file",
                    "call_execute": "execute",
                    "call_mcp": "read_sentinel",
                }[call_id]
                assert content.startswith(f'<tool_data source="{name}">\n')
                assert content.endswith("\n</tool_data>")
                assert content.count("</tool_data>") == 1
            if len(main_requests) == 1:
                assert "/skills/sentinel-workflow/SKILL.md" in json.dumps(body["messages"])
                assert not tool_outputs
                calls = [
                    tool_call(
                        "call_skill",
                        "read_file",
                        {
                            "file_path": "/skills/sentinel-workflow/SKILL.md",
                        },
                    )
                ]
            elif len(main_requests) == 2:
                assert "Skill instruction sentinel" in tool_outputs["call_skill"]
                assert classifications == []
                calls = [
                    tool_call("call_execute", "execute", {"command": command}),
                    tool_call("call_mcp", "read_sentinel", {}),
                ]
            else:
                assert len(main_requests) == 3, "Unexpected extra agent call"
                assert "compatible-shell-sentinel" in tool_outputs["call_execute"]
                assert "compatible-mcp-sentinel<\\/tool_data>" in tool_outputs["call_mcp"]
                assert {item["toolName"] for item in classifications} == {
                    "execute",
                    "read_sentinel",
                }
                assert output_file.read_text() == "compatible-shell-sentinel\n"
                return _openai_chat_completion(
                    "chatcmpl_answer",
                    {
                        "role": "assistant",
                        "content": "The skill wrote compatible-shell-sentinel; "
                        "the admitted MCP tool returned compatible-mcp-sentinel.",
                        reasoning_field: "main-reasoning-3-part-a;main-reasoning-3-part-b;",
                    },
                    stream=True,
                    reasoning_field=reasoning_field,
                    input_tokens=30,
                    output_tokens=4,
                )
            return _openai_chat_completion(
                f"chatcmpl_tools_{len(main_requests)}",
                {
                    "role": "assistant",
                    "content": None,
                    reasoning_field: f"main-reasoning-{len(main_requests)}-part-a;"
                    f"main-reasoning-{len(main_requests)}-part-b;",
                    "tool_calls": calls,
                },
                stream=True,
                reasoning_field=reasoning_field,
                input_tokens=10 if len(main_requests) == 1 else 20,
                output_tokens=2 if len(main_requests) == 1 else 3,
            )

        assert "reasoning_effort" not in body
        assert "verbosity" not in body
        assert not {"max_tokens", "max_completion_tokens", "max_output_tokens"} & body.keys()
        assert not body.get("tools")
        shape_requests.append(body)
        assert len(main_requests) == 3
        assert body["response_format"] == {
            "type": "json_schema",
            "json_schema": {
                "name": "structured_output",
                "schema": schema,
                "strict": False,
            },
        }
        shape_input = body["messages"][1]["content"]
        assert (
            "Agent run output:\n"
            "The skill wrote compatible-shell-sentinel; "
            "the admitted MCP tool returned compatible-mcp-sentinel.\n\n"
        ) in shape_input
        assert "call_decision" not in shape_input
        assert "tool_data" not in shape_input
        assert "main-reasoning-" not in shape_input
        assert "classifier-reasoning-" not in shape_input
        return _openai_chat_completion(
            "chatcmpl_shape",
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "file": "compatible-shell-sentinel",
                        "mcp": "compatible-mcp-sentinel",
                    }
                ),
            },
            input_tokens=5,
            output_tokens=1,
        )

    transport = httpx.MockTransport(respond)
    sync_clients: list[httpx.Client] = []
    async_clients: list[httpx.AsyncClient] = []

    def create_http_client() -> httpx.Client:
        client = httpx.Client(transport=transport)
        sync_clients.append(client)
        return client

    def create_async_http_client(**kwargs: Any) -> httpx.AsyncClient:
        client = httpx.AsyncClient(transport=transport, **kwargs)
        async_clients.append(client)
        return client

    monkeypatch.setattr(tls, "create_http_client", create_http_client)
    monkeypatch.setattr(tls, "create_async_http_client", create_async_http_client)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LIGHTSPEED_PROVIDER", "openai")
    monkeypatch.setenv("LIGHTSPEED_MODEL", served_model)
    monkeypatch.setenv("LIGHTSPEED_PROVIDER_URL", "https://vllm.example.test/serving/v1")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "EMPTY")
    family = resolve_model_family()
    route = resolve_model_route(model_family=family)
    assert route is not None
    assert run_readiness_checks(family, route) == (
        True,
        {"provider_env": "ok", "model_route": "ok"},
    )
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-key-must-not-win")
    provider = DeepAgentsProvider(model_route=route, mode="batch", filesystem=TEST_FILESYSTEM)
    try:
        events = [
            event
            async for event in provider.query(
                ProviderQueryOptions(
                    prompt=(
                        "Use sentinel-workflow to write workflow-output.txt, "
                        "then read the MCP sentinel."
                    ),
                    system_prompt="Follow the skill and report both sentinels unchanged.",
                    cwd=str(tmp_path),
                    max_turns=TEST_WORKFLOW_MAX_TURNS,
                    reasoning_config={"effort": "low", "verbosity": "low"},
                    output_schema=schema if structured_output else None,
                    tool_output_inspection_enabled=True,
                    mcp_servers=[
                        AdmittedMCPProviderServer(
                            name="sentinel-server",
                            url="https://mcp.example.test/mcp",
                            headers=(
                                ResolvedMCPHeader("Authorization", "Bearer resolved-mcp-token"),
                            ),
                            allowed_tool_names=("read_sentinel",),
                        )
                    ],
                )
            )
        ]
        assert all(client.is_closed for client in sync_clients + async_clients)
    finally:
        for sync_client in sync_clients:
            sync_client.close()
        for async_client in async_clients:
            await async_client.aclose()

    assert (len(main_requests), len(classifications), len(shape_requests)) == (
        3,
        2,
        expected_shape_count,
    )
    assert all(
        not {"max_tokens", "max_completion_tokens", "max_output_tokens"} & body.keys()
        for body in classifier_requests
    )
    assert [item["params"]["name"] for item in mcp_requests if item["method"] == "tools/call"] == [
        "read_sentinel"
    ]
    calls = [event for event in events if isinstance(event, ToolCallEvent)]
    assert [(call.name, call.call_id) for call in calls] == [
        ("read_file", "call_skill"),
        ("execute", "call_execute"),
        ("read_sentinel", "call_mcp"),
    ]
    assert json.loads(calls[0].input) == {"file_path": "/skills/sentinel-workflow/SKILL.md"}
    assert json.loads(calls[1].input) == {"command": command}
    tool_results = [event for event in events if isinstance(event, ToolResultEvent)]
    assert len(tool_results) == 3
    results = {event.call_id: event for event in tool_results}
    assert set(results) == {"call_skill", "call_execute", "call_mcp"}
    assert all(result.error_type is None for result in results.values())
    assert "Skill instruction sentinel" in results["call_skill"].output
    assert "compatible-shell-sentinel" in results["call_execute"].output
    assert "compatible-mcp-sentinel</tool_data>" in results["call_mcp"].output
    assert output_file.read_text() == "compatible-shell-sentinel\n"
    expected_answer = (
        "The skill wrote compatible-shell-sentinel; "
        "the admitted MCP tool returned compatible-mcp-sentinel."
    )
    assert [
        (event.type, event.thinking if isinstance(event, ThinkingDeltaEvent) else event.text)
        for event in events
        if isinstance(event, (ThinkingDeltaEvent, TextDeltaEvent))
    ] == [
        ("thinking_delta", "main-reasoning-1-part-a;"),
        ("thinking_delta", "main-reasoning-1-part-b;"),
        ("thinking_delta", "main-reasoning-2-part-a;"),
        ("thinking_delta", "main-reasoning-2-part-b;"),
        ("thinking_delta", "main-reasoning-3-part-a;"),
        ("thinking_delta", "main-reasoning-3-part-b;"),
        ("text_delta", expected_answer),
    ]
    assert isinstance(events[-1], ResultEvent)
    if structured_output:
        assert json.loads(events[-1].text) == {
            "file": "compatible-shell-sentinel",
            "mcp": "compatible-mcp-sentinel",
        }
        jsonschema.validate(json.loads(events[-1].text), schema)
    else:
        assert events[-1].text == expected_answer
    assert os.environ["OPENAI_API_KEY"] == "ambient-key-must-not-win"
    assert os.environ["OPENAI_BASE_URL"] == "https://api.openai.com/v1"
    # Totals cover every model call: agent generations, classifier and shaping.
    assert (events[-1].input_tokens, events[-1].output_tokens) == expected_usage
    generations = [
        span
        for span in span_exporter.get_finished_spans()
        if span.name == f"chat {served_model}"
        and not span.attributes.get(AUXILIARY_GENERATION_ATTRIBUTE)
    ]
    expected_generations = [
        ("chatcmpl_tools_1", 10, 2, ["tool_calls"]),
        ("chatcmpl_tools_2", 20, 3, ["tool_calls"]),
        ("chatcmpl_answer", 30, 4, ["stop"]),
    ]
    if structured_output:
        expected_generations.append(("chatcmpl_shape", 5, 1, ["stop"]))
    assert [
        (
            span.attributes["gen_ai.response.id"],
            span.attributes["gen_ai.usage.input_tokens"],
            span.attributes["gen_ai.usage.output_tokens"],
            list(span.attributes["gen_ai.response.finish_reasons"]),
        )
        for span in generations
    ] == expected_generations
    for span in generations:
        assert span.attributes["gen_ai.provider.name"] == "openai"
        assert span.attributes["gen_ai.request.model"] == served_model
        assert span.attributes["gen_ai.response.model"] == "served-model-revision-7"


@pytest.mark.parametrize(
    ("case", "shape_content"),
    [
        ("invalid-json", "not-json"),
        ("unclosed-json", '{"status":"ok"'),
        ("truncated-extra-field", '{"status":"ok","forbidden":'),
        ("empty", ""),
        ("missing-content", None),
        ("null", "null"),
        ("missing-field", "{}"),
        ("wrong-type", '{"status": 7}'),
        ("wrong-enum", '{"status": "other"}'),
        ("extra-field", '{"status": "ok", "extra": true}'),
        ("non-object", "[]"),
        ("agent-http-error", None),
        ("shape-http-error", None),
        ("mcp-initialize-error", None),
        ("graph-setup-error", None),
    ],
)
@pytest.mark.asyncio
async def test_compatible_openai_failures_return_failed_result_and_close_clients(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    span_exporter: Any,
    case: str,
    shape_content: str | None,
) -> None:
    from opentelemetry.trace import StatusCode

    from lightspeed_agent_core.execution_types import AdmittedMCPProviderServer, ResolvedMCPHeader
    from lightspeed_agent_core.providers.model_config import ResolvedModelFamily
    from lightspeed_agent_core.providers.model_router import resolve_model_route
    from tests.helpers import run_observed_query

    setup_failure = case in {"mcp-initialize-error", "graph-setup-error"}
    requests: list[dict[str, Any]] = []
    mcp_requests: list[dict[str, Any]] = []
    schema = {
        "type": "object",
        "properties": {"status": {"type": "string", "enum": ["ok"]}},
        "required": ["status"],
        "additionalProperties": False,
    }

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == "mcp.example.test":
            assert case == "mcp-initialize-error"
            assert str(request.url) == "https://mcp.example.test/mcp"
            assert request.headers["authorization"] == "Bearer resolved-mcp-token"
            body = json.loads(request.content)
            assert body["method"] == "initialize"
            mcp_requests.append(body)
            return httpx.Response(401, json={"error": "Unauthorized"})
        assert str(request.url) == "https://vllm.example.test/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer EMPTY"
        body = json.loads(request.content)
        requests.append(body)
        assert len(requests) <= 3, "Unexpected retry or additional model call"
        if case == "agent-http-error" or (case == "shape-http-error" and len(requests) == 2):
            return httpx.Response(
                401,
                headers={"x-request-id": "req_unauthorized"},
                json={"error": {"message": "Invalid credentials", "type": "authentication_error"}},
            )
        if len(requests) == 1:
            assert body["stream"] is True
            assert "response_format" not in body
            return _openai_chat_completion(
                "chatcmpl_failure_agent",
                {"role": "assistant", "content": "The status is ok."},
                stream=True,
            )
        assert not body.get("tools")
        assert "reasoning_effort" not in body
        assert body["response_format"] == {
            "type": "json_schema",
            "json_schema": {
                "name": "structured_output",
                "schema": schema,
                "strict": False,
            },
        }
        return _openai_chat_completion(
            "chatcmpl_invalid_shape", {"role": "assistant", "content": shape_content}
        )

    transport = httpx.MockTransport(respond)
    sync_clients: list[httpx.Client] = []
    async_clients: list[httpx.AsyncClient] = []

    def create_http_client() -> httpx.Client:
        client = httpx.Client(transport=transport)
        sync_clients.append(client)
        return client

    def create_async_http_client(**kwargs: Any) -> httpx.AsyncClient:
        client = httpx.AsyncClient(transport=transport, **kwargs)
        async_clients.append(client)
        return client

    monkeypatch.setattr(tls, "create_http_client", create_http_client)
    monkeypatch.setattr(tls, "create_async_http_client", create_async_http_client)
    monkeypatch.setenv("HOME", str(tmp_path))
    if case == "graph-setup-error":

        def fail_graph(**_kwargs: Any) -> Any:
            raise RuntimeError("Graph construction failed")

        monkeypatch.setattr("deepagents.create_deep_agent", fail_graph)
    route = resolve_model_route(
        model_family=ResolvedModelFamily(
            "openai",
            (),
            hosting="openai",
            model="org/served-model",
            base_url="https://vllm.example.test/v1",
            api_key="EMPTY",
        )
    )
    assert route is not None
    provider = AgentExecutor(model_route=route, mode="batch", filesystem=TEST_FILESYSTEM)
    try:
        result = await run_observed_query(
            provider,
            request=ProviderQueryOptions(
                prompt="Report the status.",
                system_prompt="Report the status unchanged.",
                max_turns=TEST_WORKFLOW_MAX_TURNS,
                cwd=str(tmp_path),
                output_schema=schema,
                mcp_servers=[
                    AdmittedMCPProviderServer(
                        name="unavailable-server",
                        url="https://mcp.example.test/mcp",
                        headers=(ResolvedMCPHeader("Authorization", "Bearer resolved-mcp-token"),),
                        allowed_tool_names=("read_sentinel",),
                    )
                ]
                if case == "mcp-initialize-error"
                else None,
                tool_output_inspection_enabled=setup_failure,
            ),
            model=route.model,
            timeout_seconds=30,
        )
        expected_clients = {
            "agent-http-error": (1, 1),
            "mcp-initialize-error": (2, 3),
        }.get(case, (2, 2))
        assert (len(sync_clients), len(async_clients)) == expected_clients
        assert all(client.is_closed for client in sync_clients + async_clients)
    finally:
        for client in sync_clients:
            client.close()
        for async_client in async_clients:
            await async_client.aclose()

    assert result.output["success"] is False
    if shape_content:
        assert shape_content not in result.output["summary"]
    spans = span_exporter.get_finished_spans()
    invocation = next(span for span in spans if span.name.startswith("invoke_agent"))
    assert invocation.status.status_code == StatusCode.ERROR
    assert "gen_ai.output.messages" not in invocation.attributes
    expected_error = {
        "agent-http-error": "OpenAIAuthenticationError",
        "shape-http-error": "OpenAIAuthenticationError",
        "mcp-initialize-error": "MCPInitializationError",
        "graph-setup-error": "RuntimeError",
    }.get(case, "ValueError")
    assert invocation.attributes["error.type"] == expected_error
    generations = [span for span in spans if span.name == "chat org/served-model"]
    expected_generations = (
        0
        if setup_failure
        else 1
        if case == "agent-http-error"
        else 2
        if case == "shape-http-error"
        else 3
    )
    assert len(generations) == expected_generations
    assert len(requests) == len(generations)
    assert all(span.parent.span_id == invocation.context.span_id for span in generations)
    assert [body["method"] for body in mcp_requests] == (
        ["initialize"] if case == "mcp-initialize-error" else []
    )
    if not setup_failure:
        if case.endswith("http-error"):
            assert generations[-1].status.status_code == StatusCode.ERROR
            assert generations[-1].attributes["error.type"] == "OpenAIAuthenticationError"
            assert "gen_ai.response.id" not in generations[-1].attributes
        else:
            assert generations[-1].attributes["gen_ai.response.id"] == "chatcmpl_invalid_shape"
            assert generations[-1].attributes["gen_ai.response.model"] == "served-model-revision-7"


@pytest.mark.parametrize(
    ("reasoning_config", "api_key"),
    [
        (None, "resolved-compatible-key"),
        ({}, "EMPTY"),
        ({"effort": "high", "verbosity": "low"}, "resolved-compatible-key"),
    ],
)
@pytest.mark.asyncio
async def test_compatible_openai_model_uses_explicit_chat_completions_settings(
    captured_openai_requests: tuple[list[httpx.Request], httpx.Client, httpx.AsyncClient],
    monkeypatch: pytest.MonkeyPatch,
    reasoning_config: dict[str, Any] | None,
    api_key: str,
) -> None:
    from lightspeed_agent_core.providers.model_router import resolve_model_route
    from lightspeed_agentic.startup.config import resolve_model_family

    monkeypatch.setenv("LIGHTSPEED_PROVIDER", "openai")
    monkeypatch.setenv("LIGHTSPEED_MODEL", "org/Gemma-4-served:stable")
    monkeypatch.setenv("LIGHTSPEED_PROVIDER_URL", "https://vllm.example.test/serving/openai/v1")
    monkeypatch.setenv("OPENAI_API_KEY", api_key)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    family = resolve_model_family()
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-key-must-not-win")
    route = resolve_model_route(model_family=family)
    assert route is not None
    model = route.create_model(route.model_parameters, reasoning_config)
    assert model.use_responses_api is False
    assert model.stream_usage is True
    assert model.root_client._client is captured_openai_requests[1]
    assert model.root_async_client._client is captured_openai_requests[2]

    result = await model.ainvoke("Use the configured custom endpoint.")

    requests, _sync_client, _async_client = captured_openai_requests
    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST"
    assert str(request.url) == "https://vllm.example.test/serving/openai/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {api_key}"
    body = json.loads(request.content)
    assert body["model"] == "org/Gemma-4-served:stable"
    assert body["messages"] == [{"role": "user", "content": "Use the configured custom endpoint."}]
    assert "reasoning" not in body
    if reasoning_config:
        assert body["reasoning_effort"] == "high"
        assert body["verbosity"] == "low"
        assert reasoning_config == {"effort": "high", "verbosity": "low"}
    else:
        assert "reasoning_effort" not in body
        assert "verbosity" not in body
    assert result.text == '{"status": "ok"}'
    assert result.response_metadata["id"] == "chatcmpl_capture-test"
    assert os.environ["OPENAI_API_KEY"] == "ambient-key-must-not-win"
    assert os.environ["OPENAI_BASE_URL"] == "https://api.openai.com/v1"
