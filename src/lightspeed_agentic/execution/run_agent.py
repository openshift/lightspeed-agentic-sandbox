"""Shared agent execution for the batch entrypoint."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.trace import SpanKind, StatusCode

from lightspeed_agent_core.execution_types import (
    MCPInitializationError,
    MCPToolNameCollisionError,
    ProviderEvent,
    ProviderQueryOptions,
    ResultEvent,
    ToolExecutionError,
)
from lightspeed_agent_core.executor import MissingResultError
from lightspeed_agent_core.inspection.errors import ToolResultSafetyInspectionFailed
from lightspeed_agent_core.providers.token_usage import QueryUsage, summarize_usage
from lightspeed_agent_core.telemetry.audit import AuditLogger
from lightspeed_agent_core.telemetry.metrics import operation_duration, token_usage
from lightspeed_agent_core.telemetry.tracing import with_span_correlation
from lightspeed_agentic.telemetry.logging import EventLogger
from lightspeed_agentic.telemetry.tracing import (
    get_tracer,
    parse_traceparent,
    set_json_span_attribute,
)

logger = logging.getLogger("lightspeed_agentic")


@dataclass
class AgentResult:
    """Wraps agent output dict with token counts for Result CR publishing."""

    output: dict[str, Any] = field(default_factory=dict)
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    tool_tokens: int | None = None
    peak_input_tokens: int | None = None
    response_model: str = ""
    timed_out: bool = False
    step_limit_recovered: bool = False


class ContextFormatError(ValueError):
    """``context`` JSON is present but missing fields required for prefix formatting."""


def _require_mapping(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ContextFormatError(f"Invalid context: {path} must be a JSON object")
    return value


def _require_non_empty_str(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContextFormatError(f"Invalid context: {path} must be a non-empty string")
    return value


def format_context_prefix(context: dict[str, Any]) -> str:
    """Format context fields as a prefix block prepended to the query text."""
    if not isinstance(context, dict):
        raise ContextFormatError("Invalid context: must be a JSON object")

    lines: list[str] = ["[context]"]

    namespaces = context.get("targetNamespaces")
    if namespaces:
        if not isinstance(namespaces, list):
            raise ContextFormatError("Invalid context: targetNamespaces must be a list")
        lines.append(f"Target namespaces: {', '.join(str(ns) for ns in namespaces)}")

    if (attempt := context.get("attempt")) is not None:
        lines.append(f"Attempt: {attempt} of max")

    prev = context.get("previousAttempts")
    if prev:
        if not isinstance(prev, list):
            raise ContextFormatError("Invalid context: previousAttempts must be a list")
        lines.append("Previous attempts:")
        for i, entry in enumerate(prev):
            if not isinstance(entry, dict):
                raise ContextFormatError(
                    f"Invalid context: previousAttempts[{i}] must be a JSON object"
                )
            attempt_no = entry.get("attempt")
            if attempt_no is None:
                raise ContextFormatError(f"Invalid context: previousAttempts[{i}] missing attempt")
            reason = f": {entry['failureReason']}" if entry.get("failureReason") else ""
            lines.append(f"  Attempt {attempt_no}{reason}")

    opt = context.get("approvedOption")
    if opt is not None:
        opt = _require_mapping(opt, "approvedOption")
        title = _require_non_empty_str(opt.get("title"), "approvedOption.title")
        diagnosis = _require_mapping(opt.get("diagnosis"), "approvedOption.diagnosis")
        root_cause = _require_non_empty_str(
            diagnosis.get("rootCause"),
            "approvedOption.diagnosis.rootCause",
        )
        plan = _require_mapping(opt.get("remediationPlan"), "approvedOption.remediationPlan")
        plan_description = _require_non_empty_str(
            plan.get("description"),
            "approvedOption.remediationPlan.description",
        )
        lines.append("")
        lines.append("=== APPROVED REMEDIATION (execute ONLY these actions) ===")
        lines.append(f"Title: {title}")
        lines.append(f"Diagnosis: {root_cause}")
        lines.append(f"Plan: {plan_description}")
        lines.append(f"Reversible: {plan.get('reversible', 'unknown')}")
        actions = plan.get("actions")
        if actions:
            if not isinstance(actions, list):
                raise ContextFormatError(
                    "Invalid context: approvedOption.remediationPlan.actions must be a list"
                )
            lines.append("Actions to execute:")
            for j, action in enumerate(actions):
                if not isinstance(action, dict):
                    raise ContextFormatError(
                        f"Invalid context: approvedOption.remediationPlan.actions[{j}] "
                        "must be a JSON object"
                    )
                action_type = _require_non_empty_str(
                    action.get("type"),
                    f"approvedOption.remediationPlan.actions[{j}].type",
                )
                action_description = _require_non_empty_str(
                    action.get("description"),
                    f"approvedOption.remediationPlan.actions[{j}].description",
                )
                if cmd := action.get("command"):
                    lines.append(f"  - [{action_type}] {cmd} — {action_description}")
                else:
                    lines.append(f"  - [{action_type}] {action_description}")
        lines.append("=== DO NOT perform any actions beyond what is listed above ===")
        lines.append("")

    lines.append("[/context]")
    return "\n".join(lines)


@contextmanager
def observe_batch(
    *,
    request: ProviderQueryOptions,
    model: str,
    timeout_seconds: int,
    captures_native_tool_spans: bool,
    audit_enabled: bool = False,
    capture_content: bool = False,
    agenticrun_uid: str = "",
    traceparent: str | None = None,
    step: str = "",
) -> Iterator[
    tuple[Callable[[ProviderEvent], None], Callable[[ResultEvent | Exception], AgentResult]]
]:
    """Record sandbox telemetry and translate batch outcomes for publishing."""
    trace_id, trace_ctx = parse_traceparent(traceparent)
    tracer = get_tracer()
    audit_logger = AuditLogger(
        enabled=audit_enabled,
        capture_content=capture_content,
        capture_tool_spans=not captures_native_tool_spans,
    )

    logger.info(
        "[agent] Starting query (model=%s, provider=%s, trace_id=%s)",
        model,
        "deepagents",
        trace_id,
    )

    start_time = time.monotonic()
    result: ResultEvent | None = None
    observed: QueryUsage | None = None

    def _observed_usage() -> QueryUsage:
        nonlocal observed
        if observed is None:
            usage = request.usage
            observed = (
                summarize_usage(usage, usage.main_calls, model)
                if usage is not None
                else QueryUsage(None, None, None, None, None, model)
            )
        return observed

    def _stamp_observed_usage(observed: QueryUsage) -> None:
        audit_logger.complete(
            input_tokens=observed.input_tokens,
            output_tokens=observed.output_tokens,
            reasoning_tokens=observed.reasoning_tokens,
            span=agent_span,
        )

    def _failure_result(
        observed: QueryUsage, *, summary: str, timed_out: bool = False
    ) -> AgentResult:
        return AgentResult(
            output={"success": False, "summary": summary},
            input_tokens=observed.input_tokens,
            output_tokens=observed.output_tokens,
            reasoning_tokens=observed.reasoning_tokens,
            tool_tokens=observed.tool_tokens,
            peak_input_tokens=observed.peak_input_tokens,
            response_model=observed.model,
            timed_out=timed_out,
        )

    correlation = {}
    if step:
        correlation["agenticrun.phase"] = step
    if agenticrun_uid:
        correlation["agenticrun.uid"] = agenticrun_uid
    span_attrs: dict[str, Any] = {
        **correlation,
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.request.model": model,
    }
    if request.output_schema is not None:
        span_attrs["gen_ai.output.type"] = "json"
    agent_span = tracer.start_span(
        "invoke_agent",
        kind=SpanKind.INTERNAL,
        context=trace_ctx,
        attributes=span_attrs,
    )
    set_json_span_attribute(
        agent_span,
        "gen_ai.input.messages",
        [{"role": "user", "parts": [{"type": "text", "content": request.prompt}]}],
    )
    set_json_span_attribute(
        agent_span,
        "gen_ai.system_instructions",
        [{"type": "text", "content": request.system_prompt}],
    )
    span_ctx = with_span_correlation(
        trace.set_span_in_context(agent_span),
        correlation,
        auxiliary_generation_alias="agenticrun.generation.auxiliary",
    )
    audit_logger.set_parent_context(span_ctx)

    def _record_metrics(*, in_tokens: int | None, out_tokens: int | None, elapsed: float) -> None:
        if in_tokens:
            token_usage.labels(
                gen_ai_token_type="input",  # noqa: S106
                gen_ai_request_model=model,
                gen_ai_provider_name="deepagents",
                gen_ai_operation_name="chat",
            ).observe(in_tokens)
        if out_tokens:
            token_usage.labels(
                gen_ai_token_type="output",  # noqa: S106
                gen_ai_request_model=model,
                gen_ai_provider_name="deepagents",
                gen_ai_operation_name="chat",
            ).observe(out_tokens)
        operation_duration.labels(
            gen_ai_request_model=model,
            gen_ai_provider_name="deepagents",
            gen_ai_operation_name="chat",
        ).observe(elapsed)

    def on_event(event: ProviderEvent) -> None:
        event_logger.log(event)
        audit_logger.process_event(event)

    def finish(outcome: ResultEvent | Exception) -> AgentResult:
        nonlocal result
        if isinstance(outcome, ResultEvent):
            result = outcome
            set_json_span_attribute(
                agent_span,
                "gen_ai.output.messages",
                [{"role": "assistant", "parts": [{"type": "text", "content": result.text}]}],
            )
        elif not isinstance(outcome, MissingResultError):
            exc = outcome
            timed_out = isinstance(exc, TimeoutError)
            agent_span.set_attribute("error.type", "timeout" if timed_out else type(exc).__name__)
            agent_span.set_status(StatusCode.ERROR, "agent run failed")
            event_logger.flush()
            usage = _observed_usage()
            _stamp_observed_usage(usage)
            if timed_out:
                elapsed = time.monotonic() - start_time
                summary = (
                    f"Agent invocation exceeded timeout of {timeout_seconds}s after {elapsed:.1f}s"
                )
            else:
                summary = f"Agent error: {exc}"
                if isinstance(exc, ToolExecutionError):
                    logger.error(
                        "[agent] tool execution failed tool=%s error_type=%s",
                        exc.tool_name,
                        exc.error_type,
                    )
                elif isinstance(exc, MCPInitializationError):
                    logger.error(
                        "[agent] MCP initialization failed servers=%s error_type=%s",
                        ",".join(exc.server_names),
                        exc.error_type,
                    )
                elif isinstance(exc, MCPToolNameCollisionError):
                    logger.error(
                        "[agent] MCP tool name collision servers=%s tool=%s "
                        "reason=duplicate_tool_name",
                        ",".join(exc.server_names),
                        exc.tool_name,
                    )
                else:
                    logger.error("[agent] query error", exc_info=exc)
            return _failure_result(usage, summary=summary, timed_out=timed_out)

        text = result.text if result is not None else ""
        if not text:
            agent_span.set_attribute("error.type", "empty_response")
            agent_span.set_status(StatusCode.ERROR, "agent run failed")
            output = {"success": False, "summary": "Agent returned empty response"}
        else:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                output = {"success": True, "summary": text, **parsed}
                logger.info("[agent] query complete: success=%s", output["success"])
            else:
                logger.info("[agent] query complete (text response)")
                output = {"success": True, "summary": text}

        if result is None:
            agent_result = _failure_result(
                _observed_usage(), summary="Agent returned empty response"
            )
        else:
            agent_result = AgentResult(
                output=output,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                reasoning_tokens=result.reasoning_tokens,
                tool_tokens=result.tool_tokens,
                peak_input_tokens=result.peak_input_tokens,
                response_model=result.response_model,
                step_limit_recovered=bool(text) and result.step_limit_recovered,
            )
        audit_logger.complete(
            input_tokens=agent_result.input_tokens,
            output_tokens=agent_result.output_tokens,
            reasoning_tokens=agent_result.reasoning_tokens,
            span=agent_span,
        )
        return agent_result

    try:
        event_logger = EventLogger("run")
        token = otel_context.attach(span_ctx)
        try:
            yield on_event, finish
        except (asyncio.CancelledError, ToolResultSafetyInspectionFailed) as exc:
            agent_span.set_attribute("error.type", type(exc).__name__)
            agent_span.set_status(StatusCode.ERROR, "agent run failed")
            if isinstance(exc, asyncio.CancelledError):
                audit_logger.close_pending_tools()
            else:
                event_logger.flush()
                _stamp_observed_usage(_observed_usage())
            raise
        finally:
            otel_context.detach(token)
    finally:
        agent_span.end()
        input_tokens = result.input_tokens if result is not None else None
        output_tokens = result.output_tokens if result is not None else None
        if input_tokens is None or output_tokens is None:
            usage = _observed_usage()
            if input_tokens is None:
                input_tokens = usage.input_tokens
            if output_tokens is None:
                output_tokens = usage.output_tokens
        _record_metrics(
            in_tokens=input_tokens,
            out_tokens=output_tokens,
            elapsed=time.monotonic() - start_time,
        )
