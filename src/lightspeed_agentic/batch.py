"""Batch entrypoint — read /input, run agent, publish Result CR, exit.

Reads input ConfigMap files from /input/, runs the LLM provider, creates the
Result CR from result-template, updates status via the Kubernetes API, and
exits 0 on sandbox success (including agent failure).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lightspeed_agent_core.execution_types import ProviderQueryOptions
from lightspeed_agent_core.executor import AgentExecutor
from lightspeed_agent_core.inspection.errors import ToolResultSafetyInspectionFailed
from lightspeed_agent_core.providers.deepagents import DeepAgentsFilesystemPolicy
from lightspeed_agent_core.providers.model_router import resolve_model_route
from lightspeed_agent_core.providers.token_usage import InvocationUsage
from lightspeed_agentic.execution.mcp import (
    MCPConfigError,
    MCPPolicyEntry,
    discover_and_admit_mcp_servers,
    parse_mcp_servers,
    render_mcp_policy_context,
    split_admitted_mcp_servers,
)
from lightspeed_agentic.execution.run_agent import (
    AgentResult,
    ContextFormatError,
    format_context_prefix,
    observe_batch,
)
from lightspeed_agentic.publish_results.publish import (
    PublishError,
    publish_agent_result,
    step_from_result_template,
    write_termination_log,
)
from lightspeed_agentic.startup.config import (
    parse_agent_timeout,
    parse_context_window,
    parse_max_output_tokens,
    parse_max_turns,
    parse_reasoning_config,
    parse_tool_output_inspection_enabled,
    parse_tool_output_redaction_enabled,
    resolve_model_family,
)
from lightspeed_agentic.startup.readiness import run_readiness_checks
from lightspeed_agentic.startup.tls import configure_tls
from lightspeed_agentic.telemetry.tracing import init_tracer, otel_runtime_enabled, shutdown_tracer

logger = logging.getLogger(__name__)

INPUT_DIR = "/input"
DEFAULT_SYSTEM_PROMPT = "You are an AI agent."
DEFAULT_SKILLS_DIR = "/app/skills"
TRACEPARENT_ENV = "TRACEPARENT"


class InputReadError(Exception):
    """Required batch input could not be read (spec B6)."""


@dataclass(frozen=True)
class BatchInput:
    """Parsed contents of the operator input ConfigMap mount."""

    query: str
    """Step query text from ``/input/query``."""

    output_schema: dict[str, Any]
    """Structured output JSON schema from ``/input/output-schema``."""

    context: dict[str, Any]
    """Workflow context from ``/input/context``."""

    result_template: dict[str, Any]
    """Pre-filled Result CR template from ``/input/result-template``."""

    system_prompt: str | None = None
    """Optional system instructions from ``/input/system-prompt``."""


def read_batch_inputs(input_dir: str = INPUT_DIR) -> BatchInput:
    """Load required and optional files from the operator input ConfigMap mount."""
    base = Path(input_dir)
    query = _must_read_text(base / "query")
    schema_raw = _must_read_text(base / "output-schema")
    context_raw = _must_read_text(base / "context")
    template_raw = _must_read_text(base / "result-template")
    system_prompt = _read_optional_text(base / "system-prompt")

    try:
        output_schema = json.loads(schema_raw)
        context = json.loads(context_raw)
        result_template = json.loads(template_raw)
    except json.JSONDecodeError as exc:
        raise InputReadError(f"invalid JSON in {input_dir}: {exc}") from exc

    if not isinstance(output_schema, dict):
        raise InputReadError("output-schema must be a JSON object")
    if not isinstance(context, dict):
        raise InputReadError("context must be a JSON object")
    if not isinstance(result_template, dict):
        raise InputReadError("result-template must be a JSON object")

    return BatchInput(
        query=query,
        output_schema=output_schema,
        context=context,
        result_template=result_template,
        system_prompt=system_prompt,
    )


def _must_read_text(path: Path) -> str:
    """Read a required input file; raise InputReadError on failure."""
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise InputReadError(f"read {path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise InputReadError(f"read {path}: invalid UTF-8") from exc


def _read_optional_text(path: Path) -> str | None:
    """Read an optional input file; return None when absent or empty."""
    try:
        text = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise InputReadError(f"read {path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise InputReadError(f"read {path}: invalid UTF-8") from exc
    return text or None


def main() -> None:
    """Run the batch workflow from the synchronous CLI."""
    asyncio.run(_batch())


def _publish_execution_outcome(
    *, template: dict[str, Any], outcome: AgentResult, started_at: datetime, completed_at: datetime
) -> None:
    """Publish one finished execution outcome without re-entering execution."""
    publish_agent_result(
        template,
        outcome.output,
        started_at=started_at,
        completed_at=completed_at,
        input_tokens=outcome.input_tokens,
        output_tokens=outcome.output_tokens,
        reasoning_tokens=outcome.reasoning_tokens,
        tool_tokens=outcome.tool_tokens,
        peak_input_tokens=outcome.peak_input_tokens,
        response_model=outcome.response_model,
        timed_out=outcome.timed_out,
        step_limit_recovered=outcome.step_limit_recovered,
    )


async def _batch() -> None:
    """Read /input, run the agent, publish the Result CR, and exit.

    On input or publish infrastructure failure, writes to the termination log
    and exits non-zero. Agent failure still publishes a Result CR and exits 0.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    build_version = os.environ.get("LIGHTSPEED_BUILD_VERSION", "unknown").strip() or "unknown"
    logger.info("batch sandbox starting build=%s", build_version)

    try:
        inputs = read_batch_inputs()
    except InputReadError as exc:
        write_termination_log(str(exc))
        sys.exit(1)
        return

    try:
        step = step_from_result_template(inputs.result_template)
    except ValueError as exc:
        write_termination_log(str(exc))
        sys.exit(1)
        return

    agenticrun_uid = os.environ.get("LIGHTSPEED_AGENTICRUN_UID", "").strip()
    agenticrun_phase = os.environ.get("LIGHTSPEED_AGENTICRUN_STEP", "").strip()

    target_ns = _pick_namespace(inputs.context)
    logger.info(
        "step=%s query_len=%d target_ns=%s kind=%s",
        step,
        len(inputs.query),
        target_ns,
        inputs.result_template.get("kind"),
    )

    otel_active = False
    try:
        configure_tls()
        model_family = resolve_model_family()
        model_route = resolve_model_route(model_family=model_family)
        reasoning_config = parse_reasoning_config()
        mcp_servers = parse_mcp_servers()
        agent_timeout_seconds = parse_agent_timeout()
        agent_max_turns = parse_max_turns()
        context_window = parse_context_window()
        max_output_tokens = parse_max_output_tokens()
        tool_output_inspection_enabled = parse_tool_output_inspection_enabled()
        tool_output_redaction_enabled = parse_tool_output_redaction_enabled()
        readiness_ok, readiness_checks = run_readiness_checks(model_family, model_route)
        if not readiness_ok:
            write_termination_log(_format_readiness_failure(readiness_checks))
            sys.exit(1)
            return

        if otel_runtime_enabled():
            init_tracer(
                agenticrun_uid=agenticrun_uid,
                agenticrun_phase=agenticrun_phase,
            )
            otel_active = True

        admitted_mcp_servers = await discover_and_admit_mcp_servers(mcp_servers)
        provider_mcp_servers, mcp_policies = split_admitted_mcp_servers(admitted_mcp_servers)
        skills_dir = os.environ.get("LIGHTSPEED_SKILLS_DIR", DEFAULT_SKILLS_DIR)
        executor = AgentExecutor(
            model_route=model_route,
            mode="batch",
            context_window=context_window,
            max_output_tokens=max_output_tokens,
            filesystem=DeepAgentsFilesystemPolicy(
                startup_input_dir=Path(INPUT_DIR),
                artifacts_dir=Path(os.environ.get("HOME", "/home/agent")) / ".deepagents",
                inherit_shell_env=True,
                skills_dir=Path(skills_dir),
            ),
            tool_output_redaction_enabled=tool_output_redaction_enabled,
        )
        model = model_route.model
        audit_enabled = os.environ.get("LIGHTSPEED_AUDIT_ENABLED", "").strip().lower() == "true"
        capture_content = _resolve_capture_content(audit_enabled)

        logger.info(
            "provider=%s model=%s audit=%s capture_content=%s",
            "deepagents",
            model,
            audit_enabled,
            capture_content,
        )

        system_prompt = _build_system_prompt(
            inputs.system_prompt or DEFAULT_SYSTEM_PROMPT,
            step=step,
            mcp_policies=mcp_policies,
        )
        traceparent = _resolve_traceparent()
        started_at = datetime.now(UTC)
        try:
            prefix = format_context_prefix(inputs.context) if inputs.context else ""
        except ContextFormatError as exc:
            agent_result = AgentResult(output={"success": False, "summary": str(exc)})
        else:
            deadline = time.monotonic() + agent_timeout_seconds
            request = ProviderQueryOptions(
                prompt=f"{prefix}\n\n{inputs.query}" if prefix else inputs.query,
                system_prompt=system_prompt,
                output_schema=inputs.output_schema,
                cwd=skills_dir,
                max_turns=agent_max_turns,
                mcp_servers=provider_mcp_servers,
                reasoning_config=reasoning_config,
                tool_output_inspection_enabled=tool_output_inspection_enabled,
                deadline=deadline,
                usage=InvocationUsage(route_model=model),
            )
            with observe_batch(
                request=request,
                model=model,
                timeout_seconds=agent_timeout_seconds,
                captures_native_tool_spans=executor.captures_native_tool_spans,
                audit_enabled=audit_enabled,
                capture_content=capture_content,
                agenticrun_uid=agenticrun_uid,
                traceparent=traceparent,
                step=agenticrun_phase,
            ) as (on_event, finish):
                try:
                    terminal = await asyncio.wait_for(
                        executor.batch_query(request=request, on_event=on_event),
                        timeout=deadline - time.monotonic(),
                    )
                except ToolResultSafetyInspectionFailed:
                    raise
                except Exception as exc:
                    agent_result = finish(exc)
                else:
                    agent_result = finish(terminal)
    except ToolResultSafetyInspectionFailed:
        write_termination_log("ToolResultSafetyInspectionFailed")
        sys.exit(1)
        return
    except MCPConfigError as exc:
        write_termination_log(str(exc))
        sys.exit(1)
        return
    except ValueError as exc:
        write_termination_log(str(exc))
        sys.exit(1)
        return
    except Exception as exc:
        logger.exception("batch execution failed")
        write_termination_log(str(exc))
        sys.exit(1)
        return
    else:
        # Publication only consumes the completed outcome; it cannot re-enter execution.
        try:
            _publish_execution_outcome(
                template=inputs.result_template,
                outcome=agent_result,
                started_at=started_at,
                completed_at=datetime.now(UTC),
            )
        except (PublishError, ValueError) as exc:
            logger.error("batch result publication failed: %s", exc)
            write_termination_log(str(exc))
            sys.exit(1)
            return
        except Exception as exc:
            logger.exception("batch result publication failed")
            write_termination_log(str(exc))
            sys.exit(1)
            return
        logger.info("status updated — exiting 0")
    finally:
        if otel_active:
            shutdown_tracer()


def _build_system_prompt(
    base_prompt: str,
    *,
    step: str,
    mcp_policies: list[MCPPolicyEntry],
) -> str:
    """Add admitted MCP policy guidance only to the analysis prompt."""
    if step != "analysis":
        return base_prompt
    policy_context = render_mcp_policy_context(mcp_policies)
    if not policy_context:
        return base_prompt
    return f"{base_prompt}\n\n{policy_context}"


def _format_readiness_failure(checks: dict[str, str]) -> str:
    """Human-readable termination-log message for failed readiness checks."""
    detail = "; ".join(f"{name}={status}" for name, status in checks.items())
    return f"readiness failed: {detail}"


def _pick_namespace(context: dict[str, Any]) -> str:
    """Return the first target namespace from context, or ``default``."""
    namespaces = context.get("targetNamespaces")
    if isinstance(namespaces, list) and namespaces and namespaces[0]:
        return str(namespaces[0])
    return "default"


def _resolve_traceparent() -> str | None:
    """Read W3C traceparent from TRACEPARENT env (operator phase span linkage)."""
    raw = os.environ.get(TRACEPARENT_ENV, "").strip()
    return raw or None


def _resolve_capture_content(audit_enabled: bool) -> bool:
    """Resolve whether ``gen_ai.choice`` events include completion/reasoning text.

    Defaults to ``audit_enabled`` when ``LIGHTSPEED_CAPTURE_CONTENT`` is unset.
    Explicit ``true`` / ``false`` overrides the default.
    """
    raw = os.environ.get("LIGHTSPEED_CAPTURE_CONTENT", "").strip().lower()
    if raw == "false":
        return False
    if raw == "true":
        return True
    return audit_enabled


if __name__ == "__main__":
    main()
