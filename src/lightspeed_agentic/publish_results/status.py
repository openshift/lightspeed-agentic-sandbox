"""Build Result CR status dicts from schema-driven agent output.

Agent field shapes come from /input/output-schema — this module does not
validate or reshape them. It copies allowed keys per Result kind, wraps
lifecycle conditions, and sets failureReason when the agent or sandbox
reports failure.

For AnalysisResult, ``_sanitize_analysis_options`` truncates string fields
that exceed CRD maxLength limits, removes per-option diagnosis dicts
whose required fields are empty, and drops RBAC rules that fail the CRD constraints on a rule
(non-empty apiGroups/resources/verbs with non-empty string items,
non-empty justification), preventing CRD
validation failures on publish (OLS-3864, OLS-3465).
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from lightspeed_agentic.publish_results.rbac_rules import rbac_rule_violation

logger = logging.getLogger(__name__)

CONDITION_STARTED = "Started"
CONDITION_COMPLETED = "Completed"
REASON_STEP_STARTED = "StepStarted"
REASON_SUCCEEDED = "Succeeded"
REASON_FAILED = "Failed"
REASON_AGENT_TIMEOUT = "AgentTimeout"

ACTION_REQUIRED_TRUE = "True"
ACTION_REQUIRED_FALSE = "False"

# CRD maxLength limits for AnalysisResult option fields.  Must stay in
# sync with the operator constants in sandbox_agent.go.
_MAX_LEN_OPTION_TITLE = 256
_MAX_LEN_OPTION_SUMMARY = 1024
_MAX_LEN_DIAGNOSIS_SUMMARY = 8192
_MAX_LEN_DIAGNOSIS_ROOT_CAUSE = 1024
_MAX_LEN_PLAN_DESCRIPTION = 8192
_MAX_LEN_ACTION_COMMAND = 4096
_MAX_LEN_ACTION_TYPE = 256
_MAX_LEN_ACTION_DESCRIPTION = 4096
_MAX_LEN_ROLLBACK_DESCRIPTION = 4096
_MAX_LEN_ROLLBACK_COMMAND = 4096
_MAX_LEN_VERIFICATION_DESCRIPTION = 4096
_MAX_LEN_VERIFICATION_STEP_NAME = 253
_MAX_LEN_VERIFICATION_STEP_COMMAND = 4096
_MAX_LEN_VERIFICATION_STEP_EXPECTED = 1024
_MAX_LEN_VERIFICATION_STEP_TYPE = 256
_MAX_LEN_RBAC_JUSTIFICATION = 1024
_MAX_RBAC_SCOPE_RULES = 50  # CRD maxItems on namespaceScoped/clusterScoped
_MAX_OPTIONS = 10

# Result kind → agent output keys copied into status (schema-owned shapes).
_STATUS_FIELDS_BY_KIND: dict[str, tuple[str, ...]] = {
    "AnalysisResult": ("options", "actionRequired", "diagnosis"),
    "ExecutionResult": ("actionsTaken",),
    "VerificationResult": ("checks", "summary"),
    "EscalationResult": ("summary", "content"),
}


def format_condition_time(when: datetime) -> str:
    """Format a timestamp for Kubernetes condition lastTransitionTime (RFC3339)."""
    if when.tzinfo is None:
        return when.isoformat() + "Z"
    return when.isoformat().replace("+00:00", "Z")


def action_required_value(value: bool) -> str:
    """Convert agent boolean actionRequired to CRD ActionRequiredValue."""
    return ACTION_REQUIRED_TRUE if value else ACTION_REQUIRED_FALSE


def build_conditions(
    *,
    started_at: datetime,
    completed_at: datetime,
    succeeded: bool,
    timed_out: bool = False,
) -> list[dict[str, Any]]:
    """Build Started + Completed conditions for a Result CR status."""
    if timed_out:
        completed_reason = REASON_AGENT_TIMEOUT
        completed_message = "Agent invocation timeout"
    elif succeeded:
        completed_reason = REASON_SUCCEEDED
        completed_message = "Step completed"
    else:
        completed_reason = REASON_FAILED
        completed_message = "Step failed"

    return [
        {
            "type": CONDITION_STARTED,
            "status": "True",
            "reason": REASON_STEP_STARTED,
            "message": "Step started",
            "lastTransitionTime": format_condition_time(started_at),
        },
        {
            "type": CONDITION_COMPLETED,
            "status": "True",
            "reason": completed_reason,
            "message": completed_message,
            "lastTransitionTime": format_condition_time(completed_at),
        },
    ]


def _infer_failure_reason(
    agent_output: dict[str, Any],
    failure_reason: str | None,
) -> str | None:
    """Resolve failureReason from explicit input or agent success=false."""
    if failure_reason is not None:
        return failure_reason
    if agent_output.get("success") is False:
        summary = agent_output.get("summary")
        if isinstance(summary, str) and summary:
            return summary
        return "Agent reported failure"
    return None


def _agent_succeeded(agent_output: dict[str, Any], failure_reason: str | None) -> bool:
    """Whether the agent run should be recorded as succeeded on the Result CR."""
    if failure_reason is not None:
        return False
    success = agent_output.get("success")
    if success is False:
        return False
    if success is True:
        return True
    # Analysis schema has no top-level success — absence means agent completed.
    return True


def _strip_empty_values(obj: Any) -> None:
    """Remove empty strings, lists, and dicts in-place so CRD constraints hold.

    Avoids violating minLength/minItems/minProperties on published status.
    LLMs often produce empty placeholders (e.g. ``"rootCause": ""``,
    ``"clusterScoped": []``) that are valid JSON but violate Kubernetes
    CRD validation rules.
    """
    if not isinstance(obj, dict):
        return
    for key in list(obj):
        val = obj[key]
        if isinstance(val, dict):
            _strip_empty_values(val)
            if not val:
                del obj[key]
        elif isinstance(val, list):
            for item in val:
                _strip_empty_values(item)
            if not val:
                del obj[key]
        elif isinstance(val, str) and val == "":
            del obj[key]


def _truncate(value: str, max_len: int) -> str:
    """Truncate a string to *max_len* characters."""
    if len(value) <= max_len:
        return value
    return value[:max_len]


def _sanitize_diagnosis(diag: dict[str, Any]) -> None:
    """Truncate diagnosis string fields to CRD maxLength limits."""
    if isinstance(diag.get("summary"), str):
        diag["summary"] = _truncate(diag["summary"], _MAX_LEN_DIAGNOSIS_SUMMARY)
    if isinstance(diag.get("rootCause"), str):
        diag["rootCause"] = _truncate(diag["rootCause"], _MAX_LEN_DIAGNOSIS_ROOT_CAUSE)


def _sanitize_analysis_options(
    options: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Sanitize analysis options so they pass CRD validation.

    Returns ``(options, errors)`` where *errors* lists structural problems
    (pairing violations, incomplete diagnosis, oversized RBAC scope lists)
    that must cause the step to fail.  Oversized-string truncation is silent
    salvage; structural incompleteness is not.
    """
    errors: list[str] = []
    options[:] = [o for o in options if isinstance(o, dict)]
    if len(options) > _MAX_OPTIONS:
        logger.warning(
            "analysis options truncated from %d to %d (CRD limit)",
            len(options),
            _MAX_OPTIONS,
        )
        options[:] = options[:_MAX_OPTIONS]
    for idx, opt in enumerate(options):
        # --- truncate top-level option fields ---
        if isinstance(opt.get("title"), str):
            opt["title"] = _truncate(opt["title"], _MAX_LEN_OPTION_TITLE)
        if isinstance(opt.get("summary"), str):
            opt["summary"] = _truncate(opt["summary"], _MAX_LEN_OPTION_SUMMARY)

        # --- diagnosis / remediationPlan pairing ---
        diag = opt.get("diagnosis")
        has_plan = "remediationPlan" in opt
        diag_valid = False
        if isinstance(diag, dict):
            has_summary = isinstance(diag.get("summary"), str) and diag["summary"]
            has_root = isinstance(diag.get("rootCause"), str) and diag["rootCause"]
            if has_summary and has_root:
                _sanitize_diagnosis(diag)
                diag_valid = True
            else:
                errors.append(f"option {idx}: incomplete diagnosis")
                opt.pop("diagnosis", None)
                opt.pop("remediationPlan", None)
        elif has_plan:
            errors.append(f"option {idx}: remediationPlan without diagnosis")
            opt.pop("diagnosis", None)
            opt.pop("remediationPlan", None)

        if diag_valid and not has_plan:
            errors.append(f"option {idx}: diagnosis without remediationPlan")
            opt.pop("diagnosis", None)

        # --- remediation plan ---
        plan = opt.get("remediationPlan")
        if isinstance(plan, dict):
            if isinstance(plan.get("description"), str):
                plan["description"] = _truncate(plan["description"], _MAX_LEN_PLAN_DESCRIPTION)
            for action in plan.get("actions") or []:
                if not isinstance(action, dict):
                    continue
                if isinstance(action.get("command"), str):
                    action["command"] = _truncate(action["command"], _MAX_LEN_ACTION_COMMAND)
                if isinstance(action.get("type"), str):
                    action["type"] = _truncate(action["type"], _MAX_LEN_ACTION_TYPE)
                if isinstance(action.get("description"), str):
                    max_len = _MAX_LEN_ACTION_DESCRIPTION
                    action["description"] = _truncate(action["description"], max_len)
            rollback = plan.get("rollbackPlan")
            if isinstance(rollback, dict):
                if isinstance(rollback.get("description"), str):
                    max_len = _MAX_LEN_ROLLBACK_DESCRIPTION
                    rollback["description"] = _truncate(rollback["description"], max_len)
                if isinstance(rollback.get("command"), str):
                    rollback["command"] = _truncate(rollback["command"], _MAX_LEN_ROLLBACK_COMMAND)

        # --- verification ---
        verif = opt.get("verification")
        if isinstance(verif, dict):
            if isinstance(verif.get("description"), str):
                max_len = _MAX_LEN_VERIFICATION_DESCRIPTION
                verif["description"] = _truncate(verif["description"], max_len)
            for step in verif.get("steps") or []:
                if not isinstance(step, dict):
                    continue
                if isinstance(step.get("name"), str):
                    step["name"] = _truncate(step["name"], _MAX_LEN_VERIFICATION_STEP_NAME)
                if isinstance(step.get("command"), str):
                    step["command"] = _truncate(step["command"], _MAX_LEN_VERIFICATION_STEP_COMMAND)
                if isinstance(step.get("expected"), str):
                    max_len = _MAX_LEN_VERIFICATION_STEP_EXPECTED
                    step["expected"] = _truncate(step["expected"], max_len)
                if isinstance(step.get("type"), str):
                    step["type"] = _truncate(step["type"], _MAX_LEN_VERIFICATION_STEP_TYPE)

        # --- rbac ---
        # OLS-3465: LLMs sometimes hedge by emitting speculative rules with
        # empty apiGroups/resources/verbs, empty-string items, or empty
        # justifications instead of omitting them. Such rules violate the
        # CRD's rule schema (required lists with MinItems=1 and item
        # MinLength/MaxLength, valid namespace, valid resourceNames; the
        # full contract lives in rbac_rules.py), and
        # _strip_empty_values would delete empty keys/strings but keep the
        # rule, producing a "Required value" rejection that loses the entire
        # analysis. Drop the whole rule instead (silent salvage per run-api.md
        # rule 21b); empty scope lists and empty rbac objects are removed
        # later by _strip_empty_values. A scope list exceeding the CRD
        # maxItems fails the step instead (structural violation below).
        if "rbac" in opt and not isinstance(opt["rbac"], dict):
            rbac_value = opt["rbac"]
            # Strippable empties (""/[]/{}) are removed by _strip_empty_values
            # before the patch; anything else that is not a JSON object fails
            # the CRD's type and would reject the whole patch, so drop it.
            if rbac_value is None or rbac_value not in ("", [], {}):
                logger.warning("dropping malformed rbac in option %d: not a JSON object", idx)
                del opt["rbac"]
        rbac = opt.get("rbac")
        if isinstance(rbac, dict):
            for scope in ("namespaceScoped", "clusterScoped"):
                if scope not in rbac:
                    continue
                rules = rbac[scope]
                if not isinstance(rules, list):
                    # Same salvage as above: strippable empties are fine,
                    # other non-lists would reject the patch.
                    if rules is None or rules not in ("", {}):
                        logger.warning(
                            "dropping malformed %s RBAC scope in option %d: not a list",
                            scope,
                            idx,
                        )
                        del rbac[scope]
                    continue
                kept: list[dict[str, Any]] = []
                for rule in rules:
                    if not isinstance(rule, dict):
                        logger.warning("dropping non-dict RBAC rule in option %d %s", idx, scope)
                        continue
                    violation = rbac_rule_violation(rule)
                    if violation:
                        logger.warning(
                            "dropping RBAC rule in option %d %s: %s",
                            idx,
                            scope,
                            violation,
                        )
                        continue
                    if isinstance(rule.get("justification"), str):
                        max_len = _MAX_LEN_RBAC_JUSTIFICATION
                        rule["justification"] = _truncate(rule["justification"], max_len)
                    kept.append(rule)
                if len(kept) > _MAX_RBAC_SCOPE_RULES:
                    # Structural violation: silently dropping valid rules
                    # would change the permission set the analysis describes,
                    # so fail the step instead. Remove the over-limit scope
                    # so this failure status patch itself stays CRD-valid.
                    errors.append(
                        f"option {idx}: {scope} RBAC rules exceed the CRD "
                        f"maxItems limit of {_MAX_RBAC_SCOPE_RULES} (got {len(kept)})"
                    )
                    del rbac[scope]
                    continue
                rbac[scope] = kept

    return options, errors


def _build_token_usage(
    *,
    input_tokens: int | None,
    output_tokens: int | None,
    reasoning_tokens: int | None,
    tool_tokens: int | None,
    peak_input_tokens: int | None,
    response_model: str,
) -> dict[str, Any] | None:
    """Assemble tokenUsage, omitting unreported values and clamping to totals.

    ``None`` means "never observed", which is omitted rather than published as
    zero; only a counter that was actually reported can appear. When no counter
    was observed at all, the whole record is omitted.
    """
    token_usage: dict[str, Any] = {}
    if input_tokens is not None:
        token_usage["inputTokens"] = max(0, input_tokens)
    if output_tokens is not None:
        token_usage["outputTokens"] = max(0, output_tokens)
    # CRD validation requires non-negative counts, and each estimate is a subset
    # of the total it is derived from.
    if reasoning_tokens is not None:
        reasoning = max(0, reasoning_tokens)
        if output_tokens is not None:
            reasoning = min(reasoning, max(0, output_tokens))
        token_usage["reasoningTokens"] = reasoning
    if tool_tokens is not None:
        tool = max(0, tool_tokens)
        if input_tokens is not None:
            tool = min(tool, max(0, input_tokens))
        token_usage["toolTokens"] = tool
    if peak_input_tokens is not None:
        peak = max(0, peak_input_tokens)
        if input_tokens is not None:
            peak = min(peak, max(0, input_tokens))
        token_usage["peakInputTokens"] = peak
    if not token_usage:
        return None
    if response_model:
        token_usage["model"] = response_model
    return token_usage


def build_status(
    kind: str,
    agent_output: dict[str, Any],
    *,
    failure_reason: str | None = None,
    started_at: datetime,
    completed_at: datetime,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    reasoning_tokens: int | None = None,
    tool_tokens: int | None = None,
    peak_input_tokens: int | None = None,
    response_model: str = "",
    timed_out: bool = False,
) -> dict[str, Any]:
    """Assemble a Result CR status dict from agent output and lifecycle metadata.

    Parameters
    ----------
    kind:
        Result CR kind from result-template (e.g. AnalysisResult).
    agent_output:
        Parsed structured agent JSON (shape from /input/output-schema).
    failure_reason:
        Sandbox-level agent failure message (infra success, agent failed).
    started_at, completed_at:
        Wall-clock bounds for Started / Completed conditions.
    timed_out:
        Whether the agent invocation timed out (structured flag, not inferred from summary).
    """
    fields = _STATUS_FIELDS_BY_KIND.get(kind)
    if fields is None:
        msg = f"unsupported Result kind: {kind!r}"
        raise ValueError(msg)

    resolved_failure = _infer_failure_reason(agent_output, failure_reason)
    if timed_out and resolved_failure is None:
        summary = agent_output.get("summary")
        resolved_failure = (
            summary if isinstance(summary, str) and summary else "Agent invocation timeout"
        )
    succeeded = _agent_succeeded(agent_output, resolved_failure) and not timed_out

    status: dict[str, Any] = {}
    if resolved_failure is not None:
        status["failureReason"] = resolved_failure

    for key in fields:
        if key not in agent_output:
            continue
        value = agent_output[key]
        if key == "actionRequired" and isinstance(value, bool):
            value = action_required_value(value)
        status[key] = value

    if kind == "AnalysisResult" and isinstance(status.get("options"), list):
        status["options"], sanitize_errors = _sanitize_analysis_options(status["options"])
        if sanitize_errors:
            reason = "; ".join(sanitize_errors)
            logger.warning("analysis option pairing violations: %s", reason)
            status["failureReason"] = reason
            succeeded = False

    if kind == "AnalysisResult" and isinstance(status.get("diagnosis"), dict):
        _sanitize_diagnosis(status["diagnosis"])

    _strip_empty_values(status)

    status["tokenUsage"] = _build_token_usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        tool_tokens=tool_tokens,
        peak_input_tokens=peak_input_tokens,
        response_model=response_model,
    )
    if status["tokenUsage"] is None:
        del status["tokenUsage"]
    status["conditions"] = build_conditions(
        started_at=started_at,
        completed_at=completed_at,
        succeeded=succeeded,
        timed_out=timed_out,
    )
    return status
