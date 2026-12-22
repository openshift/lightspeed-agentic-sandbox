"""Tests for the batch entrypoint."""

# mypy: disable-error-code="import-untyped"

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import pytest

from lightspeed_agent_core.execution_types import ResultEvent
from lightspeed_agent_core.inspection.errors import ToolResultSafetyInspectionFailed
from lightspeed_agentic.batch import INPUT_DIR, BatchInput, InputReadError
from lightspeed_agentic.execution.mcp import (
    AdmittedMCPProviderServer,
    MCPConfigError,
    MCPPolicyEntry,
)
from lightspeed_agentic.execution.run_agent import AgentResult, observe_batch
from lightspeed_agentic.startup.config import ResolvedModelFamily, resolve_model_family
from tests.helpers import make_model_route

_TEMPLATE = {
    "apiVersion": "agentic.openshift.io/v1alpha1",
    "kind": "AnalysisResult",
    "metadata": {"name": "run-analysis-1", "namespace": "openshift-lightspeed"},
    "spec": {"agenticRunName": "run"},
}

_INPUTS = BatchInput(
    query="diagnose the issue",
    output_schema={"type": "object"},
    context={"targetNamespaces": ["default"]},
    result_template=_TEMPLATE,
)

_MOCK_FAMILY = ResolvedModelFamily("anthropic", ("ANTHROPIC_API_KEY",), hosting="anthropic")
_MOCK_ROUTE = make_model_route(Mock(), model="test-model")


def _terminal(result: AgentResult) -> ResultEvent:
    fields = asdict(result)
    fields["text"] = json.dumps(fields.pop("output"))
    fields.pop("timed_out")
    return ResultEvent(**fields)


class TestBatchMain:
    @pytest.mark.parametrize(
        ("hosting", "family", "base_url"),
        [
            ("anthropic", "anthropic", None),
            ("vertex", "anthropic", None),
            ("bedrock", "anthropic", None),
            ("vertex", "google", None),
            ("openai", "openai", None),
            ("openai", "openai", "https://vllm.example.test/v1"),
            ("azure", "openai", None),
        ],
    )
    def test_resolved_route_controls_provider_and_query_model(
        self, hosting: str, family: str, base_url: str | None
    ) -> None:
        from lightspeed_agentic.batch import main

        executor = Mock(captures_native_tool_spans=False)
        result = AgentResult(output={"success": True, "summary": "done"})
        with (
            patch.dict(
                os.environ,
                {
                    "LIGHTSPEED_PROVIDER": hosting,
                    "LIGHTSPEED_MODEL_PROVIDER": family,
                    "LIGHTSPEED_MODEL": "exact-configured-model",
                    "LIGHTSPEED_PROVIDER_URL": base_url or "",
                    "LIGHTSPEED_AGENT_TIMEOUT_SECONDS": "300",
                    "LIGHTSPEED_AGENT_MAX_TURNS": "200",
                    "LIGHTSPEED_TOOL_OUTPUT_REDACTION_ENABLED": "false",
                    "AZURE_OPENAI_API_KEY": "test-key",
                },
                clear=True,
            ),
            patch("lightspeed_agentic.batch.read_batch_inputs", return_value=_INPUTS),
            patch("lightspeed_agentic.batch.configure_tls"),
            patch(
                "lightspeed_agentic.batch.resolve_model_family", wraps=resolve_model_family
            ) as resolve_family,
            patch(
                "lightspeed_agentic.batch.run_readiness_checks", return_value=(True, {})
            ) as ready,
            patch("lightspeed_agentic.batch.AgentExecutor", return_value=executor) as create,
            patch.object(
                executor,
                "batch_query",
                new_callable=AsyncMock,
                return_value=_terminal(result),
            ) as query,
            patch("lightspeed_agentic.batch.publish_agent_result") as publish,
            patch("lightspeed_agentic.batch.write_termination_log"),
            patch("lightspeed_agentic.batch.sys.exit") as exit_mock,
        ):
            main()

        resolve_family.assert_called_once_with()
        assert ready.call_args.args[0].name == family
        assert not create.call_args.args
        assert create.call_args.kwargs["mode"] == "batch"
        filesystem = create.call_args.kwargs["filesystem"]
        assert filesystem.startup_input_dir == Path(INPUT_DIR)
        assert filesystem.artifacts_dir == Path("/home/agent/.deepagents")
        assert filesystem.inherit_shell_env is True
        assert filesystem.skills_dir == Path("/app/skills")
        assert create.call_args.kwargs["tool_output_redaction_enabled"] is False
        assert ready.call_args.args[1] is create.call_args.kwargs["model_route"]
        query.assert_awaited_once()
        route = create.call_args.kwargs["model_route"]
        assert route.model == "exact-configured-model"
        expected_route = (
            "anthropic"
            if hosting == "anthropic"
            else ("openai-compatible" if base_url else "openai")
            if hosting == "openai"
            else "azure"
            if hosting == "azure"
            else f"{hosting}/{family if hosting == 'vertex' else 'anthropic'}"
        )
        assert route.route == expected_route
        assert publish.call_args.args[1] == result.output
        exit_mock.assert_not_called()

    @pytest.mark.parametrize(("value", "expected"), [(None, None), ("200000", 200000)])
    def test_context_window_reaches_executor(self, value: str | None, expected: int | None) -> None:
        """The optional context window is passed to the executor, and unset stays None."""
        from lightspeed_agentic.batch import main

        env = {
            "LIGHTSPEED_PROVIDER": "anthropic",
            "LIGHTSPEED_MODEL": "configured-model",
            "ANTHROPIC_API_KEY": "test-key",
            "LIGHTSPEED_AGENT_TIMEOUT_SECONDS": "300",
            "LIGHTSPEED_AGENT_MAX_TURNS": "200",
        }
        if value is not None:
            env["LIGHTSPEED_CONTEXT_WINDOW"] = value
        executor = Mock(captures_native_tool_spans=False)
        result = AgentResult(output={"success": True, "summary": "done"})
        with (
            patch.dict(os.environ, env, clear=True),
            patch("lightspeed_agentic.batch.read_batch_inputs", return_value=_INPUTS),
            patch("lightspeed_agentic.batch.configure_tls"),
            patch("lightspeed_agentic.batch.run_readiness_checks", return_value=(True, {})),
            patch("lightspeed_agentic.batch.AgentExecutor", return_value=executor) as create,
            patch.object(
                executor, "batch_query", new_callable=AsyncMock, return_value=_terminal(result)
            ),
            patch("lightspeed_agentic.batch.publish_agent_result"),
            patch("lightspeed_agentic.batch.write_termination_log"),
            patch("lightspeed_agentic.batch.sys.exit") as exit_mock,
        ):
            main()

        assert create.call_args.kwargs["context_window"] == expected
        exit_mock.assert_not_called()

    @pytest.mark.parametrize(("value", "expected"), [(None, None), ("16384", 16384)])
    def test_max_output_tokens_reaches_executor(
        self, value: str | None, expected: int | None
    ) -> None:
        """The optional output-token limit is passed to the executor, and unset stays None."""
        from lightspeed_agentic.batch import main

        env = {
            "LIGHTSPEED_PROVIDER": "anthropic",
            "LIGHTSPEED_MODEL": "configured-model",
            "ANTHROPIC_API_KEY": "test-key",
            "LIGHTSPEED_AGENT_TIMEOUT_SECONDS": "300",
            "LIGHTSPEED_AGENT_MAX_TURNS": "200",
        }
        if value is not None:
            env["LIGHTSPEED_MAX_OUTPUT_TOKENS"] = value
        executor = Mock(captures_native_tool_spans=False)
        result = AgentResult(output={"success": True, "summary": "done"})
        with (
            patch.dict(os.environ, env, clear=True),
            patch("lightspeed_agentic.batch.read_batch_inputs", return_value=_INPUTS),
            patch("lightspeed_agentic.batch.configure_tls"),
            patch("lightspeed_agentic.batch.run_readiness_checks", return_value=(True, {})),
            patch("lightspeed_agentic.batch.AgentExecutor", return_value=executor) as create,
            patch.object(
                executor, "batch_query", new_callable=AsyncMock, return_value=_terminal(result)
            ),
            patch("lightspeed_agentic.batch.publish_agent_result"),
            patch("lightspeed_agentic.batch.write_termination_log"),
            patch("lightspeed_agentic.batch.sys.exit") as exit_mock,
        ):
            main()

        assert create.call_args.kwargs["max_output_tokens"] == expected
        exit_mock.assert_not_called()

    def test_analysis_prompt_includes_policy_context(self) -> None:
        from lightspeed_agentic.batch import _build_system_prompt

        policy = MCPPolicyEntry(
            server_name="openshift",
            tool_name="delete_pod",
            rbac_metadata={"rules": [{"verbs": ["delete"]}]},
        )

        prompt = _build_system_prompt(
            "Analyze the incident.", step="analysis", mcp_policies=[policy]
        )

        assert prompt.startswith("Analyze the incident.\n\n")
        assert '"server": "openshift"' in prompt
        assert '"tool": "delete_pod"' in prompt
        assert '"verbs": ["delete"]' in prompt
        assert "https://" not in prompt

    def test_non_analysis_prompt_excludes_policy_context(self) -> None:
        from lightspeed_agentic.batch import _build_system_prompt

        policy = MCPPolicyEntry(
            server_name="openshift",
            tool_name="delete_pod",
            rbac_metadata={"rules": [{"verbs": ["delete"]}]},
        )

        assert (
            _build_system_prompt(
                "Execute the approved action.",
                step="execution",
                mcp_policies=[policy],
            )
            == "Execute the approved action."
        )

    def test_input_read_failure_writes_termination_log_and_exits(self) -> None:
        with (
            patch(
                "lightspeed_agentic.batch.read_batch_inputs",
                side_effect=InputReadError("read /input/query: missing"),
            ),
            patch("lightspeed_agentic.batch.write_termination_log") as write_log,
            patch("lightspeed_agentic.batch.sys.exit") as exit_mock,
        ):
            from lightspeed_agentic.batch import main

            main()
            write_log.assert_called_once()
            exit_mock.assert_called_once_with(1)

    def test_success_publishes_and_exits_zero(self, monkeypatch: pytest.MonkeyPatch) -> None:
        agent_result = AgentResult(
            output={
                "success": True,
                "summary": "done",
                "options": [{"title": "fix"}],
                "actionRequired": True,
                "diagnosis": {"summary": "s", "rootCause": "r"},
            },
            input_tokens=500,
            output_tokens=200,
        )
        monkeypatch.setenv("LIGHTSPEED_AGENTICRUN_UID", "run-uid")
        monkeypatch.setenv("LIGHTSPEED_AGENTICRUN_STEP", "execution")

        with (
            patch("lightspeed_agentic.batch.read_batch_inputs", return_value=_INPUTS),
            patch("lightspeed_agentic.batch.resolve_model_family", return_value=_MOCK_FAMILY),
            patch("lightspeed_agentic.batch.resolve_model_route", return_value=_MOCK_ROUTE),
            patch("lightspeed_agentic.batch.configure_tls") as configure_tls,
            patch("lightspeed_agentic.batch.parse_reasoning_config", return_value=None),
            patch("lightspeed_agentic.batch.parse_mcp_servers", return_value=["parsed-server"]),
            patch(
                "lightspeed_agentic.batch.discover_and_admit_mcp_servers",
                new_callable=AsyncMock,
                return_value=[],
            ) as discover_mcp,
            patch(
                "lightspeed_agentic.batch.split_admitted_mcp_servers",
                return_value=(
                    [
                        AdmittedMCPProviderServer(
                            name="admitted",
                            url="https://mcp.example/mcp",
                            allowed_tool_names=("get_pod",),
                        )
                    ],
                    [
                        MCPPolicyEntry(
                            server_name="admitted",
                            tool_name="delete_pod",
                            rbac_metadata={"rules": [{"verbs": ["delete"]}]},
                        )
                    ],
                ),
            ) as split_mcp,
            patch("lightspeed_agentic.batch.parse_agent_timeout", return_value=300),
            patch("lightspeed_agentic.batch.parse_max_turns", return_value=200),
            patch(
                "lightspeed_agentic.batch.run_readiness_checks",
                return_value=(True, {"provider_env": "ok"}),
            ),
            patch(
                "lightspeed_agentic.batch.AgentExecutor", return_value=Mock(batch_query=AsyncMock())
            ) as create,
            patch("lightspeed_agentic.batch.observe_batch", wraps=observe_batch) as observe,
            patch("lightspeed_agentic.batch.publish_agent_result") as publish,
            patch("lightspeed_agentic.batch.otel_runtime_enabled", return_value=True),
            patch("lightspeed_agentic.batch.init_tracer") as init_tracer,
            patch("lightspeed_agentic.batch.shutdown_tracer"),
            patch("lightspeed_agentic.batch.sys.exit") as exit_mock,
        ):
            run_query = create.return_value.batch_query
            run_query.return_value = _terminal(agent_result)
            order: list[str] = []
            init_tracer.side_effect = lambda **_kwargs: order.append("tracer")

            async def discover_for_test(_servers: list[str]) -> list[object]:
                order.append("admission")
                return []

            discover_mcp.side_effect = discover_for_test

            from lightspeed_agentic.batch import main

            main()

            configure_tls.assert_called_once_with()
            publish.assert_called_once()
            assert publish.call_args.args[1] == agent_result.output
            publish_kwargs = publish.call_args.kwargs
            assert publish_kwargs["started_at"] is not None
            assert publish_kwargs["completed_at"] is not None
            assert publish_kwargs["input_tokens"] == 500
            assert publish_kwargs["output_tokens"] == 200
            init_tracer.assert_called_once_with(
                agenticrun_uid="run-uid",
                agenticrun_phase="execution",
            )
            discover_mcp.assert_awaited_once_with(["parsed-server"])
            assert order == ["tracer", "admission"]
            split_mcp.assert_called_once_with([])
            assert run_query.call_args.kwargs["request"].mcp_servers == [
                AdmittedMCPProviderServer(
                    name="admitted",
                    url="https://mcp.example/mcp",
                    allowed_tool_names=("get_pod",),
                )
            ]
            system_prompt = run_query.call_args.kwargs["request"].system_prompt
            assert system_prompt.startswith("You are an AI agent.\n\n")
            assert '"server": "admitted"' in system_prompt
            assert '"tool": "delete_pod"' in system_prompt
            assert observe.call_args.kwargs["agenticrun_uid"] == "run-uid"
            assert observe.call_args.kwargs["step"] == "execution"
            assert observe.call_args.kwargs["timeout_seconds"] == 300
            assert run_query.call_args.kwargs["request"].max_turns == 200
            exit_mock.assert_not_called()

    def test_safety_failure_writes_marker_without_publishing_result(self) -> None:
        with (
            patch("lightspeed_agentic.batch.read_batch_inputs", return_value=_INPUTS),
            patch("lightspeed_agentic.batch.resolve_model_family", return_value=_MOCK_FAMILY),
            patch("lightspeed_agentic.batch.resolve_model_route", return_value=_MOCK_ROUTE),
            patch("lightspeed_agentic.batch.configure_tls"),
            patch("lightspeed_agentic.batch.parse_reasoning_config", return_value=None),
            patch("lightspeed_agentic.batch.parse_mcp_servers", return_value=[]),
            patch("lightspeed_agentic.batch.parse_agent_timeout", return_value=300),
            patch("lightspeed_agentic.batch.parse_max_turns", return_value=200),
            patch("lightspeed_agentic.batch.run_readiness_checks", return_value=(True, {})),
            patch(
                "lightspeed_agentic.batch.AgentExecutor",
                return_value=Mock(
                    batch_query=AsyncMock(side_effect=ToolResultSafetyInspectionFailed())
                ),
            ),
            patch("lightspeed_agentic.batch.publish_agent_result") as publish,
            patch("lightspeed_agentic.batch.write_termination_log") as write_log,
            patch("lightspeed_agentic.batch.sys.exit") as exit_mock,
        ):
            from lightspeed_agentic.batch import main

            main()

        publish.assert_not_called()
        write_log.assert_called_once_with("ToolResultSafetyInspectionFailed")
        exit_mock.assert_called_once_with(1)

    def test_capture_content_defaults_on_when_audit_enabled(self) -> None:
        """Unset LIGHTSPEED_CAPTURE_CONTENT captures content when audit is on."""
        with (
            patch.dict("os.environ", {"LIGHTSPEED_AUDIT_ENABLED": "true"}, clear=False),
            patch("lightspeed_agentic.batch.read_batch_inputs", return_value=_INPUTS),
            patch("lightspeed_agentic.batch.resolve_model_family", return_value=_MOCK_FAMILY),
            patch("lightspeed_agentic.batch.resolve_model_route", return_value=_MOCK_ROUTE),
            patch("lightspeed_agentic.batch.parse_reasoning_config", return_value=None),
            patch("lightspeed_agentic.batch.parse_mcp_servers", return_value=[]),
            patch("lightspeed_agentic.batch.parse_agent_timeout", return_value=300),
            patch("lightspeed_agentic.batch.parse_max_turns", return_value=200),
            patch(
                "lightspeed_agentic.batch.run_readiness_checks",
                return_value=(True, {"provider_env": "ok"}),
            ),
            patch("lightspeed_agentic.batch.parse_reasoning_config", return_value=None),
            patch("lightspeed_agentic.batch.parse_mcp_servers", return_value=[]),
            patch("lightspeed_agentic.batch.parse_agent_timeout", return_value=300),
            patch("lightspeed_agentic.batch.parse_max_turns", return_value=200),
            patch(
                "lightspeed_agentic.batch.AgentExecutor", return_value=Mock(batch_query=AsyncMock())
            ) as create,
            patch("lightspeed_agentic.batch.observe_batch", wraps=observe_batch) as observe,
            patch("lightspeed_agentic.batch.publish_agent_result"),
            patch("lightspeed_agentic.batch.otel_runtime_enabled", return_value=False),
        ):
            run_query = create.return_value.batch_query
            run_query.return_value = _terminal(
                AgentResult(
                    output={
                        "success": True,
                        "summary": "done",
                        "options": [],
                        "actionRequired": False,
                    },
                )
            )

            from lightspeed_agentic.batch import main

            main()

            assert observe.call_args.kwargs["capture_content"] is True

    def test_capture_content_opt_out_when_audit_enabled(self) -> None:
        with (
            patch.dict(
                "os.environ",
                {"LIGHTSPEED_AUDIT_ENABLED": "true", "LIGHTSPEED_CAPTURE_CONTENT": "false"},
                clear=False,
            ),
            patch("lightspeed_agentic.batch.read_batch_inputs", return_value=_INPUTS),
            patch("lightspeed_agentic.batch.resolve_model_family", return_value=_MOCK_FAMILY),
            patch("lightspeed_agentic.batch.resolve_model_route", return_value=_MOCK_ROUTE),
            patch("lightspeed_agentic.batch.parse_reasoning_config", return_value=None),
            patch("lightspeed_agentic.batch.parse_mcp_servers", return_value=[]),
            patch("lightspeed_agentic.batch.parse_agent_timeout", return_value=300),
            patch("lightspeed_agentic.batch.parse_max_turns", return_value=200),
            patch(
                "lightspeed_agentic.batch.run_readiness_checks",
                return_value=(True, {"provider_env": "ok"}),
            ),
            patch("lightspeed_agentic.batch.parse_reasoning_config", return_value=None),
            patch("lightspeed_agentic.batch.parse_mcp_servers", return_value=[]),
            patch("lightspeed_agentic.batch.parse_agent_timeout", return_value=300),
            patch("lightspeed_agentic.batch.parse_max_turns", return_value=200),
            patch(
                "lightspeed_agentic.batch.AgentExecutor", return_value=Mock(batch_query=AsyncMock())
            ) as create,
            patch("lightspeed_agentic.batch.observe_batch", wraps=observe_batch) as observe,
            patch("lightspeed_agentic.batch.publish_agent_result"),
            patch("lightspeed_agentic.batch.otel_runtime_enabled", return_value=False),
        ):
            run_query = create.return_value.batch_query
            run_query.return_value = _terminal(
                AgentResult(
                    output={"success": True, "summary": "done"},
                )
            )

            from lightspeed_agentic.batch import main

            main()

            assert observe.call_args.kwargs["capture_content"] is False

    def test_passes_traceparent_env_to_batch_observer(self) -> None:
        """TRACEPARENT env from operator pod spec is forwarded to batch telemetry."""
        traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"

        with (
            patch.dict("os.environ", {"TRACEPARENT": traceparent}, clear=False),
            patch("lightspeed_agentic.batch.read_batch_inputs", return_value=_INPUTS),
            patch("lightspeed_agentic.batch.resolve_model_family", return_value=_MOCK_FAMILY),
            patch("lightspeed_agentic.batch.resolve_model_route", return_value=_MOCK_ROUTE),
            patch("lightspeed_agentic.batch.parse_reasoning_config", return_value=None),
            patch("lightspeed_agentic.batch.parse_mcp_servers", return_value=[]),
            patch("lightspeed_agentic.batch.parse_agent_timeout", return_value=300),
            patch("lightspeed_agentic.batch.parse_max_turns", return_value=200),
            patch(
                "lightspeed_agentic.batch.run_readiness_checks",
                return_value=(True, {"provider_env": "ok"}),
            ),
            patch("lightspeed_agentic.batch.parse_reasoning_config", return_value=None),
            patch("lightspeed_agentic.batch.parse_mcp_servers", return_value=[]),
            patch("lightspeed_agentic.batch.parse_agent_timeout", return_value=300),
            patch("lightspeed_agentic.batch.parse_max_turns", return_value=200),
            patch(
                "lightspeed_agentic.batch.AgentExecutor", return_value=Mock(batch_query=AsyncMock())
            ) as create,
            patch("lightspeed_agentic.batch.observe_batch", wraps=observe_batch) as observe,
            patch("lightspeed_agentic.batch.publish_agent_result"),
            patch("lightspeed_agentic.batch.otel_runtime_enabled", return_value=False),
            patch("lightspeed_agentic.batch.sys.exit") as exit_mock,
        ):
            run_query = create.return_value.batch_query
            run_query.return_value = _terminal(
                AgentResult(
                    output={
                        "success": True,
                        "summary": "done",
                        "options": [{"title": "fix"}],
                        "actionRequired": True,
                        "diagnosis": {"summary": "s", "rootCause": "r"},
                    },
                )
            )

            from lightspeed_agentic.batch import main

            main()

            assert observe.call_args.kwargs["traceparent"] == traceparent
            exit_mock.assert_not_called()

    def test_readiness_failure_writes_termination_log_and_exits(self) -> None:
        checks = {
            "provider_env": "error: missing ANTHROPIC_API_KEY",
        }
        with (
            patch("lightspeed_agentic.batch.read_batch_inputs", return_value=_INPUTS),
            patch("lightspeed_agentic.batch.resolve_model_family", return_value=_MOCK_FAMILY),
            patch("lightspeed_agentic.batch.resolve_model_route", return_value=_MOCK_ROUTE),
            patch("lightspeed_agentic.batch.parse_reasoning_config", return_value=None),
            patch("lightspeed_agentic.batch.parse_mcp_servers", return_value=[]),
            patch("lightspeed_agentic.batch.parse_agent_timeout", return_value=300),
            patch("lightspeed_agentic.batch.parse_max_turns", return_value=200),
            patch("lightspeed_agentic.batch.run_readiness_checks", return_value=(False, checks)),
            patch("lightspeed_agentic.batch.write_termination_log") as write_log,
            patch("lightspeed_agentic.batch.init_tracer") as init_tracer,
            patch("lightspeed_agentic.batch.shutdown_tracer"),
            patch("lightspeed_agentic.batch.sys.exit") as exit_mock,
        ):
            from lightspeed_agentic.batch import main

            main()

            init_tracer.assert_not_called()
            write_log.assert_called_once_with(
                "readiness failed: provider_env=error: missing ANTHROPIC_API_KEY"
            )
            exit_mock.assert_called_once_with(1)

    def test_vertex_openai_exits_before_readiness_discovery_or_provider_creation(self) -> None:
        from lightspeed_agentic.batch import main

        with (
            patch.dict(
                os.environ,
                {
                    "LIGHTSPEED_PROVIDER": "vertex",
                    "LIGHTSPEED_MODEL_PROVIDER": "openai",
                    "LIGHTSPEED_MODEL": "configured-model",
                    "LIGHTSPEED_AGENT_TIMEOUT_SECONDS": "300",
                    "LIGHTSPEED_AGENT_MAX_TURNS": "200",
                },
                clear=True,
            ),
            patch("lightspeed_agentic.batch.read_batch_inputs", return_value=_INPUTS),
            patch("lightspeed_agentic.batch.configure_tls"),
            patch(
                "lightspeed_agentic.batch.run_readiness_checks",
                side_effect=AssertionError("unsupported configuration must not reach readiness"),
            ),
            patch(
                "lightspeed_agentic.batch.discover_and_admit_mcp_servers",
                side_effect=AssertionError("discovery must not run"),
            ),
            patch(
                "lightspeed_agentic.batch.AgentExecutor",
                side_effect=AssertionError("provider must not be constructed"),
            ),
            patch("lightspeed_agentic.batch.write_termination_log") as write_log,
            patch("lightspeed_agentic.batch.sys.exit") as exit_mock,
        ):
            main()

        write_log.assert_called_once_with(
            "Unknown LIGHTSPEED_MODEL_PROVIDER: 'openai'. Supported: anthropic, google"
        )
        exit_mock.assert_called_once_with(1)

    def test_azure_configuration_fails_readiness_before_discovery_or_provider_creation(
        self, tmp_path
    ) -> None:
        from lightspeed_agentic.batch import main

        with (
            patch.dict(
                os.environ,
                {
                    "LIGHTSPEED_PROVIDER": "azure",
                    "LIGHTSPEED_MODEL": "operator-deployment",
                    "LIGHTSPEED_PROVIDER_URL": "http://azure.example.test",
                    "LIGHTSPEED_LLM_CREDENTIALS_PATH": str(tmp_path),
                    "LIGHTSPEED_AGENT_TIMEOUT_SECONDS": "300",
                    "LIGHTSPEED_AGENT_MAX_TURNS": "200",
                    "AZURE_OPENAI_API_KEY": "RESOLVED-SECRET",
                },
                clear=True,
            ),
            patch("lightspeed_agentic.batch.read_batch_inputs", return_value=_INPUTS),
            patch("lightspeed_agentic.batch.configure_tls"),
            patch("lightspeed_agentic.batch.otel_runtime_enabled", return_value=False),
            patch(
                "lightspeed_agentic.batch.discover_and_admit_mcp_servers",
                side_effect=AssertionError("discovery must not run"),
            ),
            patch(
                "lightspeed_agentic.batch.AgentExecutor",
                side_effect=AssertionError("provider must not be constructed"),
            ),
            patch("lightspeed_agentic.batch.write_termination_log") as write_log,
            patch("lightspeed_agentic.batch.sys.exit") as exit_mock,
        ):
            # Real family resolution, route selection, and readiness, not a mocked verdict.
            main()

            write_log.assert_called_once_with(
                "readiness failed: provider_env=ok; "
                "provider_configuration=error: Azure OpenAI requires a resolved HTTPS endpoint; "
                "model_route=ok"
            )
            exit_mock.assert_called_once_with(1)

    @pytest.mark.parametrize(
        ("name", "value", "message"),
        [
            (
                "LIGHTSPEED_AGENT_TIMEOUT_SECONDS",
                None,
                "LIGHTSPEED_AGENT_TIMEOUT_SECONDS is required but not set",
            ),
            (
                "LIGHTSPEED_AGENT_TIMEOUT_SECONDS",
                "invalid",
                "LIGHTSPEED_AGENT_TIMEOUT_SECONDS must be a positive integer, got 'invalid'",
            ),
            (
                "LIGHTSPEED_AGENT_TIMEOUT_SECONDS",
                "0",
                "LIGHTSPEED_AGENT_TIMEOUT_SECONDS must be positive, got 0",
            ),
            (
                "LIGHTSPEED_AGENT_TIMEOUT_SECONDS",
                "-1",
                "LIGHTSPEED_AGENT_TIMEOUT_SECONDS must be positive, got -1",
            ),
            (
                "LIGHTSPEED_AGENT_MAX_TURNS",
                None,
                "LIGHTSPEED_AGENT_MAX_TURNS is required but not set",
            ),
            (
                "LIGHTSPEED_AGENT_MAX_TURNS",
                "invalid",
                "LIGHTSPEED_AGENT_MAX_TURNS must be an integer, got 'invalid'",
            ),
            (
                "LIGHTSPEED_AGENT_MAX_TURNS",
                "0",
                "LIGHTSPEED_AGENT_MAX_TURNS must be between 1 and 500, got 0",
            ),
            (
                "LIGHTSPEED_AGENT_MAX_TURNS",
                "-1",
                "LIGHTSPEED_AGENT_MAX_TURNS must be between 1 and 500, got -1",
            ),
            (
                "LIGHTSPEED_AGENT_MAX_TURNS",
                "501",
                "LIGHTSPEED_AGENT_MAX_TURNS must be between 1 and 500, got 501",
            ),
            (
                "LIGHTSPEED_CONTEXT_WINDOW",
                "0",
                "LIGHTSPEED_CONTEXT_WINDOW must be positive, got 0",
            ),
            (
                "LIGHTSPEED_CONTEXT_WINDOW",
                "abc",
                "LIGHTSPEED_CONTEXT_WINDOW must be a positive integer, got 'abc'",
            ),
            (
                "LIGHTSPEED_MAX_OUTPUT_TOKENS",
                "0",
                "LIGHTSPEED_MAX_OUTPUT_TOKENS must be positive, got 0",
            ),
            (
                "LIGHTSPEED_MAX_OUTPUT_TOKENS",
                "abc",
                "LIGHTSPEED_MAX_OUTPUT_TOKENS must be a positive integer, got 'abc'",
            ),
        ],
    )
    def test_invalid_execution_limits_terminate_before_startup(
        self, name: str, value: str | None, message: str
    ) -> None:
        """Real limit parsing fails batch startup without invoking or publishing work."""
        from lightspeed_agentic.batch import main

        env = {
            "LIGHTSPEED_PROVIDER": "anthropic",
            "LIGHTSPEED_MODEL": "configured-model",
            "ANTHROPIC_API_KEY": "test-key",
            "LIGHTSPEED_AGENT_TIMEOUT_SECONDS": "300",
            "LIGHTSPEED_AGENT_MAX_TURNS": "200",
        }
        if value is None:
            env.pop(name)
        else:
            env[name] = value

        with (
            patch.dict(os.environ, env, clear=True),
            patch("lightspeed_agentic.batch.read_batch_inputs", return_value=_INPUTS),
            patch("lightspeed_agentic.batch.configure_tls"),
            patch("lightspeed_agentic.batch.run_readiness_checks") as readiness,
            patch("lightspeed_agentic.batch.init_tracer") as init_tracer,
            patch("lightspeed_agentic.batch.discover_and_admit_mcp_servers") as discover,
            patch("lightspeed_agentic.batch.AgentExecutor") as provider,
            patch("lightspeed_agentic.batch.publish_agent_result") as publish,
            patch("lightspeed_agentic.batch.write_termination_log") as write_log,
            pytest.raises(SystemExit) as exit_info,
        ):
            main()

        assert exit_info.value.code == 1
        write_log.assert_called_once_with(message)
        readiness.assert_not_called()
        init_tracer.assert_not_called()
        discover.assert_not_called()
        provider.assert_not_called()
        publish.assert_not_called()

    def test_reasoning_config_failure_before_tracer_writes_termination_log(self) -> None:
        with (
            patch("lightspeed_agentic.batch.read_batch_inputs", return_value=_INPUTS),
            patch("lightspeed_agentic.batch.resolve_model_family", return_value=_MOCK_FAMILY),
            patch("lightspeed_agentic.batch.resolve_model_route", return_value=_MOCK_ROUTE),
            patch(
                "lightspeed_agentic.batch.parse_reasoning_config",
                side_effect=ValueError("LIGHTSPEED_REASONING_CONFIG contains invalid JSON"),
            ),
            patch("lightspeed_agentic.batch.write_termination_log") as write_log,
            patch("lightspeed_agentic.batch.init_tracer") as init_tracer,
            patch("lightspeed_agentic.batch.shutdown_tracer"),
            patch("lightspeed_agentic.batch.sys.exit") as exit_mock,
        ):
            from lightspeed_agentic.batch import main

            main()

            init_tracer.assert_not_called()
            write_log.assert_called_once_with("LIGHTSPEED_REASONING_CONFIG contains invalid JSON")
            exit_mock.assert_called_once_with(1)

    def test_skips_otel_when_unconfigured(self) -> None:
        with (
            patch("lightspeed_agentic.batch.read_batch_inputs", return_value=_INPUTS),
            patch("lightspeed_agentic.batch.resolve_model_family", return_value=_MOCK_FAMILY),
            patch("lightspeed_agentic.batch.resolve_model_route", return_value=_MOCK_ROUTE),
            patch("lightspeed_agentic.batch.parse_reasoning_config", return_value=None),
            patch("lightspeed_agentic.batch.parse_mcp_servers", return_value=[]),
            patch("lightspeed_agentic.batch.parse_agent_timeout", return_value=300),
            patch("lightspeed_agentic.batch.parse_max_turns", return_value=200),
            patch(
                "lightspeed_agentic.batch.run_readiness_checks",
                return_value=(True, {"provider_env": "ok"}),
            ),
            patch("lightspeed_agentic.batch.otel_runtime_enabled", return_value=False),
            patch(
                "lightspeed_agentic.batch.AgentExecutor", return_value=Mock(batch_query=AsyncMock())
            ) as create,
            patch("lightspeed_agentic.batch.publish_agent_result"),
            patch("lightspeed_agentic.batch.init_tracer") as init_tracer,
            patch("lightspeed_agentic.batch.shutdown_tracer") as shutdown_tracer,
        ):
            run_query = create.return_value.batch_query
            run_query.return_value = _terminal(
                AgentResult(
                    output={
                        "success": True,
                        "summary": "done",
                        "options": [{"title": "fix"}],
                        "actionRequired": True,
                        "diagnosis": {"summary": "s", "rootCause": "r"},
                    },
                )
            )

            from lightspeed_agentic.batch import main

            main()

            init_tracer.assert_not_called()
            shutdown_tracer.assert_not_called()

    def test_mcp_config_failure_before_tracer_writes_termination_log(self) -> None:
        with (
            patch("lightspeed_agentic.batch.read_batch_inputs", return_value=_INPUTS),
            patch("lightspeed_agentic.batch.resolve_model_family", return_value=_MOCK_FAMILY),
            patch("lightspeed_agentic.batch.resolve_model_route", return_value=_MOCK_ROUTE),
            patch("lightspeed_agentic.batch.parse_reasoning_config", return_value=None),
            patch(
                "lightspeed_agentic.batch.parse_mcp_servers",
                side_effect=MCPConfigError("LIGHTSPEED_MCP_SERVERS must be a JSON array"),
            ),
            patch("lightspeed_agentic.batch.parse_agent_timeout", return_value=300),
            patch("lightspeed_agentic.batch.parse_max_turns", return_value=200),
            patch("lightspeed_agentic.batch.write_termination_log") as write_log,
            patch("lightspeed_agentic.batch.init_tracer") as init_tracer,
            patch("lightspeed_agentic.batch.shutdown_tracer"),
            patch("lightspeed_agentic.batch.sys.exit") as exit_mock,
        ):
            from lightspeed_agentic.batch import main

            main()

            init_tracer.assert_not_called()
            write_log.assert_called_once_with("LIGHTSPEED_MCP_SERVERS must be a JSON array")
            exit_mock.assert_called_once_with(1)

    def test_invalid_mcp_entry_writes_termination_log(self) -> None:
        servers_json = json.dumps([{"url": "http://missing-name:8080/mcp"}])
        with (
            patch.dict(os.environ, {"LIGHTSPEED_MCP_SERVERS": servers_json}, clear=False),
            patch("lightspeed_agentic.batch.read_batch_inputs", return_value=_INPUTS),
            patch("lightspeed_agentic.batch.resolve_model_family", return_value=_MOCK_FAMILY),
            patch("lightspeed_agentic.batch.resolve_model_route", return_value=_MOCK_ROUTE),
            patch("lightspeed_agentic.batch.parse_reasoning_config", return_value=None),
            patch("lightspeed_agentic.batch.parse_mcp_servers") as parse_mcp,
            patch("lightspeed_agentic.batch.parse_agent_timeout", return_value=300),
            patch("lightspeed_agentic.batch.parse_max_turns", return_value=200),
            patch("lightspeed_agentic.batch.write_termination_log") as write_log,
            patch("lightspeed_agentic.batch.init_tracer") as init_tracer,
            patch("lightspeed_agentic.batch.shutdown_tracer"),
            patch("lightspeed_agentic.batch.sys.exit") as exit_mock,
        ):
            parse_mcp.side_effect = MCPConfigError("missing or invalid name")
            from lightspeed_agentic.batch import main

            main()

            init_tracer.assert_not_called()
            write_log.assert_called_once()
            assert "missing or invalid name" in write_log.call_args.args[0]
            exit_mock.assert_called_once_with(1)

    def test_publish_failure_writes_termination_log(self, caplog: pytest.LogCaptureFixture) -> None:
        from lightspeed_agentic.publish_results.publish import PublishError

        with (
            patch("lightspeed_agentic.batch.read_batch_inputs", return_value=_INPUTS),
            patch("lightspeed_agentic.batch.resolve_model_family", return_value=_MOCK_FAMILY),
            patch("lightspeed_agentic.batch.resolve_model_route", return_value=_MOCK_ROUTE),
            patch("lightspeed_agentic.batch.parse_reasoning_config", return_value=None),
            patch("lightspeed_agentic.batch.parse_mcp_servers", return_value=[]),
            patch("lightspeed_agentic.batch.parse_agent_timeout", return_value=300),
            patch("lightspeed_agentic.batch.parse_max_turns", return_value=200),
            patch(
                "lightspeed_agentic.batch.run_readiness_checks",
                return_value=(True, {"provider_env": "ok"}),
            ),
            patch(
                "lightspeed_agentic.batch.AgentExecutor",
                return_value=Mock(
                    batch_query=AsyncMock(
                        return_value=ResultEvent(text='{"success": true, "summary": "ok"}')
                    )
                ),
            ) as executor,
            patch(
                "lightspeed_agentic.batch.publish_agent_result",
                side_effect=PublishError("create failed"),
            ),
            patch("lightspeed_agentic.batch.write_termination_log") as write_log,
            patch("lightspeed_agentic.batch.otel_runtime_enabled", return_value=True),
            patch("lightspeed_agentic.batch.init_tracer"),
            patch("lightspeed_agentic.batch.shutdown_tracer"),
            patch("lightspeed_agentic.batch.sys.exit") as exit_mock,
        ):
            from lightspeed_agentic.batch import main

            main()

            executor.return_value.batch_query.assert_awaited_once()
            assert "batch result publication failed: create failed" in caplog.text
            assert "batch execution failed" not in caplog.text
            write_log.assert_called_once_with("create failed")
            exit_mock.assert_called_once_with(1)
