"""Tests for Result CR status assembly."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from lightspeed_agentic.publish_results.status import (
    _MAX_LEN_DIAGNOSIS_ROOT_CAUSE,
    _MAX_LEN_DIAGNOSIS_SUMMARY,
    _MAX_LEN_OPTION_SUMMARY,
    _MAX_LEN_OPTION_TITLE,
    _MAX_LEN_PLAN_DESCRIPTION,
    ACTION_REQUIRED_FALSE,
    ACTION_REQUIRED_TRUE,
    _sanitize_analysis_options,
    build_conditions,
    build_status,
    format_condition_time,
)


def _dt() -> datetime:
    return datetime(2026, 8, 15, 12, 30, 0, tzinfo=UTC)


class TestFormatConditionTime:
    def test_utc_z_suffix(self) -> None:
        assert format_condition_time(_dt()) == "2026-08-15T12:30:00Z"


class TestBuildConditions:
    def test_success_path(self) -> None:
        started = _dt()
        completed = datetime(2026, 8, 15, 12, 31, 0, tzinfo=UTC)
        conds = build_conditions(started_at=started, completed_at=completed, succeeded=True)
        assert len(conds) == 2
        assert conds[0]["type"] == "Started"
        assert conds[0]["reason"] == "StepStarted"
        assert conds[1]["type"] == "Completed"
        assert conds[1]["reason"] == "Succeeded"

    def test_failure_path(self) -> None:
        conds = build_conditions(started_at=_dt(), completed_at=_dt(), succeeded=False)
        assert conds[1]["reason"] == "Failed"


class TestBuildStatusAnalysis:
    def test_success_copies_schema_fields(self) -> None:
        agent = {
            "actionRequired": True,
            "options": [{"title": "fix"}],
            "diagnosis": {"summary": "s", "rootCause": "r"},
        }
        status = build_status(
            "AnalysisResult",
            agent,
            started_at=_dt(),
            completed_at=_dt(),
        )
        assert status["actionRequired"] == ACTION_REQUIRED_TRUE
        assert status["options"] == agent["options"]
        assert status["diagnosis"] == agent["diagnosis"]
        assert "failureReason" not in status
        assert status["conditions"][1]["reason"] == "Succeeded"

    def test_truncates_top_level_diagnosis_fields(self) -> None:
        agent = {
            "options": [],
            "diagnosis": {
                "summary": "x" * 10000,
                "rootCause": "y" * 2000,
            },
        }
        status = build_status("AnalysisResult", agent, started_at=_dt(), completed_at=_dt())
        assert len(status["diagnosis"]["summary"]) == _MAX_LEN_DIAGNOSIS_SUMMARY
        assert len(status["diagnosis"]["rootCause"]) == _MAX_LEN_DIAGNOSIS_ROOT_CAUSE

    def test_action_required_false(self) -> None:
        agent = {
            "actionRequired": False,
            "options": [],
            "diagnosis": {"summary": "s", "rootCause": "r"},
        }
        status = build_status("AnalysisResult", agent, started_at=_dt(), completed_at=_dt())
        assert status["actionRequired"] == ACTION_REQUIRED_FALSE


class TestBuildStatusExecution:
    def test_success(self) -> None:
        agent = {
            "success": True,
            "actionsTaken": [{"type": "patch", "description": "d", "outcome": "Succeeded"}],
        }
        status = build_status("ExecutionResult", agent, started_at=_dt(), completed_at=_dt())
        assert status["actionsTaken"] == agent["actionsTaken"]
        assert status["conditions"][1]["reason"] == "Succeeded"

    def test_agent_failure_from_success_false(self) -> None:
        agent = {"success": False, "summary": "patch failed", "actionsTaken": []}
        status = build_status("ExecutionResult", agent, started_at=_dt(), completed_at=_dt())
        assert status["failureReason"] == "patch failed"
        assert status["conditions"][1]["reason"] == "Failed"


class TestBuildStatusVerification:
    def test_copies_checks_and_summary(self) -> None:
        agent = {
            "success": True,
            "checks": [{"name": "c", "result": "Passed", "source": "cmd", "value": "ok"}],
            "summary": "all good",
        }
        status = build_status("VerificationResult", agent, started_at=_dt(), completed_at=_dt())
        assert status["checks"] == agent["checks"]
        assert status["summary"] == "all good"


class TestBuildStatusEscalation:
    def test_copies_summary_and_content(self) -> None:
        agent = {"success": True, "summary": "esc", "content": "details"}
        status = build_status("EscalationResult", agent, started_at=_dt(), completed_at=_dt())
        assert status["summary"] == "esc"
        assert status["content"] == "details"


class TestSanitizeAnalysisOptions:
    def test_truncates_option_title(self) -> None:
        opt = {
            "title": "x" * 300,
            "summary": "s",
            "diagnosis": {"summary": "d", "rootCause": "r"},
            "remediationPlan": {"description": "p"},
        }
        result, errors = _sanitize_analysis_options([opt])
        assert len(result[0]["title"]) == _MAX_LEN_OPTION_TITLE
        assert not errors

    def test_truncates_option_summary(self) -> None:
        opt = {
            "title": "t",
            "summary": "x" * 2000,
            "diagnosis": {"summary": "d", "rootCause": "r"},
            "remediationPlan": {"description": "p"},
        }
        result, errors = _sanitize_analysis_options([opt])
        assert len(result[0]["summary"]) == _MAX_LEN_OPTION_SUMMARY
        assert not errors

    def test_truncates_diagnosis_fields(self) -> None:
        opt = {
            "title": "t",
            "diagnosis": {
                "summary": "x" * 10000,
                "rootCause": "y" * 2000,
            },
            "remediationPlan": {"description": "p"},
        }
        result, errors = _sanitize_analysis_options([opt])
        assert len(result[0]["diagnosis"]["summary"]) == _MAX_LEN_DIAGNOSIS_SUMMARY
        assert len(result[0]["diagnosis"]["rootCause"]) == _MAX_LEN_DIAGNOSIS_ROOT_CAUSE
        assert not errors

    def test_truncates_plan_description(self) -> None:
        opt = {
            "title": "t",
            "diagnosis": {"summary": "d", "rootCause": "r"},
            "remediationPlan": {
                "description": "x" * 10000,
                "actions": [{"type": "t", "description": "d"}],
            },
        }
        result, errors = _sanitize_analysis_options([opt])
        assert len(result[0]["remediationPlan"]["description"]) == _MAX_LEN_PLAN_DESCRIPTION
        assert not errors

    def test_incomplete_diagnosis_returns_error(self) -> None:
        actions = [{"type": "t", "description": "d"}]
        opt = {
            "title": "t",
            "diagnosis": {"summary": "", "rootCause": "cause"},
            "remediationPlan": {"description": "plan", "actions": actions},
        }
        result, errors = _sanitize_analysis_options([opt])
        assert "diagnosis" not in result[0]
        assert "remediationPlan" not in result[0]
        assert len(errors) == 1
        assert "incomplete diagnosis" in errors[0]

    def test_incomplete_root_cause_returns_error(self) -> None:
        actions = [{"type": "t", "description": "d"}]
        opt = {
            "title": "t",
            "diagnosis": {"summary": "diag", "rootCause": ""},
            "remediationPlan": {"description": "plan", "actions": actions},
        }
        result, errors = _sanitize_analysis_options([opt])
        assert "diagnosis" not in result[0]
        assert "remediationPlan" not in result[0]
        assert len(errors) == 1

    def test_missing_summary_returns_error(self) -> None:
        actions = [{"type": "t", "description": "d"}]
        opt = {
            "title": "t",
            "diagnosis": {"rootCause": "cause"},
            "remediationPlan": {"description": "plan", "actions": actions},
        }
        result, errors = _sanitize_analysis_options([opt])
        assert "diagnosis" not in result[0]
        assert "remediationPlan" not in result[0]
        assert len(errors) == 1

    def test_keeps_valid_paired_diagnosis(self) -> None:
        actions = [{"type": "t", "description": "d"}]
        opt = {
            "title": "t",
            "diagnosis": {"summary": "diag", "rootCause": "cause"},
            "remediationPlan": {"description": "plan", "actions": actions},
        }
        result, errors = _sanitize_analysis_options([opt])
        assert result[0]["diagnosis"]["summary"] == "diag"
        assert result[0]["diagnosis"]["rootCause"] == "cause"
        assert "remediationPlan" in result[0]
        assert not errors

    def test_filters_non_dict_options(self) -> None:
        opts = [{"title": "t"}, "not-a-dict", 42, None]
        result, _errors = _sanitize_analysis_options(opts)
        assert len(result) == 1
        assert result[0]["title"] == "t"

    def test_truncates_options_list_to_ten(self) -> None:
        opts = [{"title": f"opt{i}"} for i in range(11)]
        result, _errors = _sanitize_analysis_options(opts)
        assert len(result) == 10
        assert result[0]["title"] == "opt0"
        assert result[9]["title"] == "opt9"

    def test_plan_without_diagnosis_returns_error(self) -> None:
        opt = {
            "title": "t",
            "remediationPlan": {"description": "plan", "actions": []},
        }
        result, errors = _sanitize_analysis_options([opt])
        assert "remediationPlan" not in result[0]
        assert len(errors) == 1
        assert "without diagnosis" in errors[0]

    def test_plan_with_non_dict_diagnosis_returns_error(self) -> None:
        opt = {
            "title": "t",
            "diagnosis": "not-a-dict",
            "remediationPlan": {"description": "plan", "actions": []},
        }
        result, errors = _sanitize_analysis_options([opt])
        assert "diagnosis" not in result[0]
        assert "remediationPlan" not in result[0]
        assert len(errors) == 1

    def test_diagnosis_without_plan_returns_error(self) -> None:
        opt = {
            "title": "t",
            "diagnosis": {"summary": "d", "rootCause": "r"},
        }
        result, errors = _sanitize_analysis_options([opt])
        assert "diagnosis" not in result[0]
        assert len(errors) == 1
        assert "without remediationPlan" in errors[0]

    def test_null_actions_does_not_crash(self) -> None:
        opt = {
            "title": "t",
            "diagnosis": {"summary": "d", "rootCause": "r"},
            "remediationPlan": {"description": "p", "actions": None},
        }
        result, _errors = _sanitize_analysis_options([opt])
        assert result[0]["remediationPlan"]["description"] == "p"

    def test_null_steps_does_not_crash(self) -> None:
        opt = {
            "title": "t",
            "verification": {"description": "v", "steps": None},
        }
        result, _errors = _sanitize_analysis_options([opt])
        assert result[0]["verification"]["description"] == "v"

    def test_invalid_diagnosis_still_sanitizes_verification(self) -> None:
        opt = {
            "title": "t",
            "diagnosis": {"summary": "", "rootCause": "r"},
            "verification": {"description": "x" * 5000},
        }
        result, errors = _sanitize_analysis_options([opt])
        assert "diagnosis" not in result[0]
        assert errors
        from lightspeed_agentic.publish_results.status import (
            _MAX_LEN_VERIFICATION_DESCRIPTION,
        )

        assert len(result[0]["verification"]["description"]) == _MAX_LEN_VERIFICATION_DESCRIPTION

    def test_build_status_fails_on_pairing_violation(self) -> None:
        agent = {
            "actionRequired": True,
            "options": [
                {
                    "title": "x" * 300,
                    "diagnosis": {"summary": "", "rootCause": "r"},
                },
            ],
        }
        status = build_status("AnalysisResult", agent, started_at=_dt(), completed_at=_dt())
        assert len(status["options"][0]["title"]) == _MAX_LEN_OPTION_TITLE
        assert "diagnosis" not in status["options"][0]
        assert "failureReason" in status
        completed = next(c for c in status["conditions"] if c["type"] == "Completed")
        assert completed["reason"] == "Failed"


class TestBuildStatusFailureReason:
    def test_explicit_failure_reason(self) -> None:
        status = build_status(
            "ExecutionResult",
            {"success": True, "actionsTaken": []},
            failure_reason="LLM timeout",
            started_at=_dt(),
            completed_at=_dt(),
        )
        assert status["failureReason"] == "LLM timeout"
        assert status["conditions"][1]["reason"] == "Failed"

    def test_unknown_kind_raises(self) -> None:
        with pytest.raises(ValueError, match="unsupported Result kind"):
            build_status("UnknownResult", {}, started_at=_dt(), completed_at=_dt())


class TestBuildStatusTokenUsage:
    """Token usage populated on all Result CR kinds (OLS-3994)."""

    @pytest.mark.parametrize(
        ("kind", "agent_output"),
        [
            ("AnalysisResult", {"actionRequired": True, "options": []}),
            ("ExecutionResult", {"success": True, "actionsTaken": []}),
            ("VerificationResult", {"success": True, "checks": [], "summary": "ok"}),
            ("EscalationResult", {"success": True, "summary": "esc", "content": "c"}),
        ],
    )
    def test_token_usage_present_on_all_kinds(self, kind: str, agent_output: dict) -> None:
        status = build_status(
            kind,
            agent_output,
            started_at=_dt(),
            completed_at=_dt(),
            input_tokens=500,
            output_tokens=200,
        )
        assert status["tokenUsage"] == {"inputTokens": 500, "outputTokens": 200}

    def test_token_usage_is_omitted_when_nothing_was_reported(self) -> None:
        status = build_status(
            "ExecutionResult",
            {"success": True, "actionsTaken": []},
            started_at=_dt(),
            completed_at=_dt(),
        )
        assert "tokenUsage" not in status

    def test_token_usage_extended_fields_present(self) -> None:
        status = build_status(
            "ExecutionResult",
            {"success": True, "actionsTaken": []},
            started_at=_dt(),
            completed_at=_dt(),
            input_tokens=500,
            output_tokens=200,
            reasoning_tokens=30,
            tool_tokens=120,
            peak_input_tokens=450,
            response_model="served-model",
        )
        assert status["tokenUsage"] == {
            "inputTokens": 500,
            "outputTokens": 200,
            "reasoningTokens": 30,
            "toolTokens": 120,
            "peakInputTokens": 450,
            "model": "served-model",
        }

    def test_token_usage_omits_unreported_optional_fields(self) -> None:
        status = build_status(
            "ExecutionResult",
            {"success": True, "actionsTaken": []},
            started_at=_dt(),
            completed_at=_dt(),
            input_tokens=500,
            output_tokens=200,
            reasoning_tokens=None,
            tool_tokens=None,
            peak_input_tokens=None,
            response_model="",
        )
        assert status["tokenUsage"] == {"inputTokens": 500, "outputTokens": 200}

    def test_token_usage_explicit_zero_reasoning_is_published(self) -> None:
        status = build_status(
            "ExecutionResult",
            {"success": True, "actionsTaken": []},
            started_at=_dt(),
            completed_at=_dt(),
            input_tokens=0,
            output_tokens=0,
            reasoning_tokens=0,
            tool_tokens=0,
            peak_input_tokens=0,
        )
        assert status["tokenUsage"] == {
            "inputTokens": 0,
            "outputTokens": 0,
            "reasoningTokens": 0,
            "toolTokens": 0,
            "peakInputTokens": 0,
        }

    def test_token_usage_omits_unreported_totals(self) -> None:
        status = build_status(
            "ExecutionResult",
            {"success": True, "actionsTaken": []},
            started_at=_dt(),
            completed_at=_dt(),
            input_tokens=500,
            output_tokens=None,
            peak_input_tokens=450,
            response_model="served-model",
        )
        assert status["tokenUsage"] == {
            "inputTokens": 500,
            "peakInputTokens": 450,
            "model": "served-model",
        }

    def test_token_usage_clamps_negative_estimates_to_zero(self) -> None:
        status = build_status(
            "ExecutionResult",
            {"success": True, "actionsTaken": []},
            started_at=_dt(),
            completed_at=_dt(),
            input_tokens=10,
            output_tokens=5,
            reasoning_tokens=-1,
            tool_tokens=-2,
            peak_input_tokens=-3,
        )
        assert status["tokenUsage"] == {
            "inputTokens": 10,
            "outputTokens": 5,
            "reasoningTokens": 0,
            "toolTokens": 0,
            "peakInputTokens": 0,
        }

    def test_token_usage_clamps_each_extended_field(self) -> None:
        status = build_status(
            "ExecutionResult",
            {"success": True, "actionsTaken": []},
            started_at=_dt(),
            completed_at=_dt(),
            input_tokens=100,
            output_tokens=50,
            reasoning_tokens=80,
            tool_tokens=150,
            peak_input_tokens=700,
            response_model="served-model",
        )
        assert status["tokenUsage"] == {
            "inputTokens": 100,
            "outputTokens": 50,
            "reasoningTokens": 50,
            "toolTokens": 100,
            "peakInputTokens": 100,
            "model": "served-model",
        }

    def test_token_usage_zero_when_provider_reports_no_usage(self) -> None:
        status = build_status(
            "AnalysisResult",
            {"actionRequired": False, "options": []},
            started_at=_dt(),
            completed_at=_dt(),
            input_tokens=0,
            output_tokens=0,
        )
        assert status["tokenUsage"] == {"inputTokens": 0, "outputTokens": 0}


class TestBuildConditionsTimeout:
    """Agent timeout handling in build_conditions (OLS-4024)."""

    def test_timeout_sets_agent_timeout_reason(self) -> None:
        """When timed_out=True, reason is AgentTimeout."""
        started = _dt()
        completed = datetime(2026, 8, 15, 12, 31, 0, tzinfo=UTC)
        conds = build_conditions(
            started_at=started,
            completed_at=completed,
            succeeded=False,
            timed_out=True,
        )
        assert conds[1]["reason"] == "AgentTimeout"
        assert conds[1]["message"] == "Agent invocation timeout"

    def test_timeout_overrides_success_flag(self) -> None:
        """When timed_out=True, AgentTimeout reason takes precedence over succeeded=True."""
        started = _dt()
        completed = datetime(2026, 8, 15, 12, 31, 0, tzinfo=UTC)
        conds = build_conditions(
            started_at=started,
            completed_at=completed,
            succeeded=True,
            timed_out=True,
        )
        assert conds[1]["reason"] == "AgentTimeout"

    def test_timeout_status_includes_failure_reason_even_if_success_flag_is_wrong(self) -> None:
        status = build_status(
            "AnalysisResult",
            {"success": True, "summary": "timeout summary"},
            started_at=_dt(),
            completed_at=_dt(),
            timed_out=True,
        )

        assert status["failureReason"] == "timeout summary"
        assert status["conditions"][1]["reason"] == "AgentTimeout"

    def test_success_when_timed_out_false(self) -> None:
        """When timed_out=False and succeeded=True, reason is Succeeded."""
        conds = build_conditions(
            started_at=_dt(),
            completed_at=_dt(),
            succeeded=True,
            timed_out=False,
        )
        assert conds[1]["reason"] == "Succeeded"

    def test_failed_when_timed_out_false(self) -> None:
        """When timed_out=False and succeeded=False, reason is Failed."""
        conds = build_conditions(
            started_at=_dt(),
            completed_at=_dt(),
            succeeded=False,
            timed_out=False,
        )
        assert conds[1]["reason"] == "Failed"


def _option(**overrides: Any) -> dict:
    """Minimal analysis option with an optional rbac override."""
    opt = {
        "title": "Restart deployment",
        "diagnosis": {"summary": "s", "rootCause": "r"},
        "remediationPlan": {
            "description": "plan",
            "actions": [{"command": "kubectl ...", "type": "mutation", "description": "d"}],
        },
    }
    opt.update(overrides)
    return opt


class TestBuildStatusRbacCrdValidation:
    """OLS-3465: hedged RBAC entries must not produce CRD-invalid status.

    The analysis agent (observed with OpenAI models) sometimes hedges by
    emitting speculative RBAC rules with empty ``resources``/``verbs`` or
    empty ``justification`` instead of omitting them. The published status
    must still satisfy the AnalysisResult CRD, or the API server rejects the
    patch and the entire analysis is lost.
    """

    def test_hedged_rule_with_empty_resources_and_verbs(self) -> None:
        """Example 1 from OLS-3465: clusterScoped rule with empty arrays."""
        agent = {
            "actionRequired": True,
            "options": [
                _option(
                    rbac={
                        "clusterScoped": [
                            {
                                "apiGroups": ["route.openshift.io"],
                                "resources": [],
                                "verbs": [],
                                "justification": (
                                    "May need to list/get cluster-wide route info "
                                    "(may be unnecessary)"
                                ),
                            }
                        ]
                    }
                )
            ],
        }
        status = build_status(
            "AnalysisResult",
            agent,
            started_at=_dt(),
            completed_at=_dt(),
        )
        # The hedged rule is dropped; empty clusterScoped list and rbac object
        # cascade away; the option itself survives.
        assert "rbac" not in status["options"][0]
        assert status["options"][0]["title"] == "Restart deployment"

    def test_hedged_rule_with_empty_string_justification(self) -> None:
        """OLS-3465 review: empty justification fails CRD minLength after
        _strip_empty_values deletes the key, producing a Required-value
        rejection. The whole rule must be dropped instead."""
        agent = {
            "actionRequired": True,
            "options": [
                _option(
                    rbac={
                        "namespaceScoped": [
                            {
                                "namespace": "prod",
                                "apiGroups": ["apps"],
                                "resources": ["deployments"],
                                "verbs": ["patch"],
                                "justification": "",
                            }
                        ]
                    }
                )
            ],
        }
        status = build_status(
            "AnalysisResult",
            agent,
            started_at=_dt(),
            completed_at=_dt(),
        )
        assert "rbac" not in status["options"][0]

    def test_hedged_rule_with_empty_string_list_items(self) -> None:
        """OLS-3465 review: empty strings inside resources/verbs pass a
        truthiness check but fail the CRD's item minLength; _strip_empty_values
        does not inspect list items. The whole rule must be dropped."""
        agent = {
            "actionRequired": True,
            "options": [
                _option(
                    rbac={
                        "clusterScoped": [
                            {
                                "apiGroups": [""],  # valid core group
                                "resources": [""],
                                "verbs": ["get", ""],
                                "justification": "maybe list nodes",
                            }
                        ]
                    }
                )
            ],
        }
        status = build_status(
            "AnalysisResult",
            agent,
            started_at=_dt(),
            completed_at=_dt(),
        )
        assert "rbac" not in status["options"][0]

    def test_hedged_rule_dropped_but_valid_rules_and_options_survive(self) -> None:
        """Ticket case: a hedged rule must not lose valid rules in the same
        scope or valid RBAC in other options — only the hedged rule goes."""
        valid_ns = {
            "namespace": "prod",
            "apiGroups": ["apps"],
            "resources": ["deployments"],
            "verbs": ["patch"],
            "justification": "kubectl patch deployment/foo -n prod",
        }
        valid_cluster = {
            "apiGroups": [""],
            "resources": ["nodes"],
            "verbs": ["get"],
            "justification": "oc get nodes for diagnosis",
        }
        hedged = {
            "apiGroups": ["route.openshift.io"],
            "resources": [],
            "verbs": [],
            "justification": "may be unnecessary",
        }
        agent = {
            "actionRequired": True,
            "options": [
                _option(
                    rbac={
                        "namespaceScoped": [dict(valid_ns)],
                        "clusterScoped": [hedged, dict(valid_cluster)],
                    }
                ),
                _option(
                    title="Second option",
                    rbac={"namespaceScoped": [dict(valid_ns)]},
                ),
            ],
        }
        status = build_status(
            "AnalysisResult",
            agent,
            started_at=_dt(),
            completed_at=_dt(),
        )
        # Only the hedged rule is dropped; everything else is unchanged.
        assert status["options"][0]["rbac"]["namespaceScoped"] == [valid_ns]
        assert status["options"][0]["rbac"]["clusterScoped"] == [valid_cluster]
        assert status["options"][1]["rbac"]["namespaceScoped"] == [valid_ns]

    def test_non_string_api_groups_entry_drops_only_malformed_rule(self) -> None:
        """OLS-3465 follow-up: ``apiGroups: [123]`` passes a truthiness check
        but fails the CRD's item ``type: string``, which would make the API
        server reject the entire AnalysisResult status patch. Only the
        malformed rule is dropped; valid rules and the rest of the
        recommendation survive."""
        valid_ns = {
            "namespace": "prod",
            "apiGroups": ["apps"],
            "resources": ["deployments"],
            "verbs": ["patch"],
            "justification": "kubectl patch deployment/foo -n prod",
        }
        valid_core = {
            "apiGroups": [""],
            "resources": ["nodes"],
            "verbs": ["get"],
            "justification": "oc get nodes for diagnosis",
        }
        malformed = {
            "apiGroups": [123],
            "resources": ["routes"],
            "verbs": ["get"],
            "justification": "oc get routes",
        }
        agent = {
            "actionRequired": True,
            "options": [
                _option(
                    rbac={
                        "namespaceScoped": [malformed, dict(valid_ns)],
                        "clusterScoped": [dict(valid_core)],
                    }
                ),
            ],
        }
        status = build_status(
            "AnalysisResult",
            agent,
            started_at=_dt(),
            completed_at=_dt(),
        )
        assert status["options"][0]["rbac"]["namespaceScoped"] == [valid_ns]
        assert status["options"][0]["rbac"]["clusterScoped"] == [valid_core]
        assert status["options"][0]["title"] == "Restart deployment"

    def test_invalid_namespace_drops_only_malformed_rule(self) -> None:
        """OLS-3465 follow-up: a namespace that fails the CRD's DNS-label
        validation (CEL rule runs on both scopes) would make the API server
        reject the entire patch. Only the malformed rule is dropped — the
        sandbox must not instead delete the namespace key, which would
        silently change what a namespaceScoped rule targets."""
        valid_ns = {
            "namespace": "prod",
            "apiGroups": ["apps"],
            "resources": ["deployments"],
            "verbs": ["patch"],
            "justification": "kubectl patch deployment/foo -n prod",
        }
        valid_cluster = {
            "apiGroups": [""],
            "resources": ["nodes"],
            "verbs": ["get"],
            "justification": "oc get nodes for diagnosis",
        }
        bad_ns = {
            "namespace": "Prod",  # uppercase fails the DNS-label CEL rule
            "apiGroups": ["apps"],
            "resources": ["deployments"],
            "verbs": ["patch"],
            "justification": "kubectl patch deployment/foo",
        }
        agent = {
            "actionRequired": True,
            "options": [
                _option(
                    rbac={
                        "namespaceScoped": [bad_ns, dict(valid_ns)],
                        "clusterScoped": [dict(valid_cluster)],
                    }
                ),
            ],
        }
        status = build_status(
            "AnalysisResult",
            agent,
            started_at=_dt(),
            completed_at=_dt(),
        )
        assert status["options"][0]["rbac"]["namespaceScoped"] == [valid_ns]
        assert status["options"][0]["rbac"]["clusterScoped"] == [valid_cluster]
        assert status["options"][0]["title"] == "Restart deployment"

    def test_invalid_resource_names_drops_only_malformed_rule(self) -> None:
        """OLS-3465 follow-up: `resourceNames: [""]` passes truthiness and
        survives _strip_empty_values (which never inspects list items) but
        fails the CRD's item MinLength. Dropping only the resourceNames key
        would widen the rule from named resources to all of the type, so the
        whole rule must go."""
        valid_named = {
            "namespace": "prod",
            "apiGroups": ["route.openshift.io"],
            "resources": ["routes"],
            "resourceNames": ["router-a"],
            "verbs": ["get"],
            "justification": "oc get route/router-a -n prod",
        }
        malformed = {
            "namespace": "prod",
            "apiGroups": ["route.openshift.io"],
            "resources": ["routes"],
            "resourceNames": [""],
            "verbs": ["get"],
            "justification": "oc get routes -n prod",
        }
        agent = {
            "actionRequired": True,
            "options": [
                _option(
                    rbac={"namespaceScoped": [malformed, dict(valid_named)]},
                ),
            ],
        }
        status = build_status(
            "AnalysisResult",
            agent,
            started_at=_dt(),
            completed_at=_dt(),
        )
        assert status["options"][0]["rbac"]["namespaceScoped"] == [valid_named]

    def test_over_length_items_drop_only_malformed_rule(self) -> None:
        """OLS-3465 follow-up: a 64-char verb fails the CRD item MaxLength
        and rejects the whole patch. Nothing truncates list items (truncating
        a permission name changes what the rule grants), so the rule is
        dropped; valid rules survive untouched."""
        valid_ns = {
            "namespace": "prod",
            "apiGroups": ["apps"],
            "resources": ["deployments"],
            "verbs": ["patch"],
            "justification": "kubectl patch deployment/foo -n prod",
        }
        over_length = {
            "apiGroups": ["apps"],
            "resources": ["deployments"],
            "verbs": ["x" * 64],
            "justification": "hallucinated garbage verb",
        }
        agent = {
            "actionRequired": True,
            "options": [
                _option(
                    rbac={
                        "namespaceScoped": [over_length, dict(valid_ns)],
                    }
                ),
            ],
        }
        status = build_status(
            "AnalysisResult",
            agent,
            started_at=_dt(),
            completed_at=_dt(),
        )
        assert status["options"][0]["rbac"]["namespaceScoped"] == [valid_ns]

    def test_oversized_rule_dropped_valid_sibling_survives(self) -> None:
        """Review follow-up: a rule with 21 valid resources passes every
        item check but violates the CRD's MaxItems=20, which rejects the
        whole patch. The oversized rule is dropped, never shortened —
        shortening a permission list changes what the rule describes.
        A valid sibling in the same scope survives."""
        valid_ns = {
            "namespace": "prod",
            "apiGroups": ["apps"],
            "resources": ["deployments"],
            "verbs": ["patch"],
            "justification": "kubectl patch deployment/foo -n prod",
        }
        oversized = {
            "namespace": "prod",
            "apiGroups": ["apps"],
            "resources": [f"resource-{i}" for i in range(21)],
            "verbs": ["get"],
            "justification": "list many resources",
        }
        agent = {
            "actionRequired": True,
            "options": [
                _option(
                    rbac={
                        "namespaceScoped": [oversized, dict(valid_ns)],
                    }
                ),
            ],
        }
        status = build_status(
            "AnalysisResult",
            agent,
            started_at=_dt(),
            completed_at=_dt(),
        )
        assert status["options"][0]["rbac"]["namespaceScoped"] == [valid_ns]
        assert status["options"][0]["title"] == "Restart deployment"

    def test_oversized_scope_list_fails_the_step(self) -> None:
        """Scope lists have CRD maxItems=50. An over-limit scope is a
        structural violation: the step fails with a failureReason naming
        the option, scope, and limit, and the over-limit scope is removed
        so the failure status patch itself stays CRD-valid. Valid rules
        are never silently dropped — removing them changes the permission
        set the analysis describes."""
        rules = [
            {
                "namespace": "prod",
                "apiGroups": ["apps"],
                "resources": ["deployments"],
                "verbs": ["get"],
                "justification": f"rule {i}",
            }
            for i in range(51)
        ]
        valid_cluster = {
            "apiGroups": [""],
            "resources": ["nodes"],
            "verbs": ["get"],
            "justification": "oc get nodes for diagnosis",
        }
        agent = {
            "actionRequired": True,
            "options": [
                _option(
                    rbac={
                        "namespaceScoped": rules,
                        "clusterScoped": [valid_cluster],
                    }
                ),
            ],
        }
        status = build_status(
            "AnalysisResult",
            agent,
            started_at=_dt(),
            completed_at=_dt(),
        )
        assert status["failureReason"] == (
            "option 0: namespaceScoped RBAC rules exceed the CRD maxItems limit of 50 (got 51)"
        )
        assert "namespaceScoped" not in status["options"][0]["rbac"]
        assert status["options"][0]["rbac"]["clusterScoped"] == [valid_cluster]
        completed = next(c for c in status["conditions"] if c["type"] == "Completed")
        assert completed["reason"] == "Failed"

    def test_malformed_rbac_value_dropped_option_survives(self) -> None:
        """Full CRD audit: rbac is type: object; a non-object value is not
        stripped by _strip_empty_values and would reject the whole patch.
        The malformed rbac key is dropped; the sibling option survives."""
        valid_ns = {
            "namespace": "prod",
            "apiGroups": ["apps"],
            "resources": ["deployments"],
            "verbs": ["patch"],
            "justification": "kubectl patch deployment/foo -n prod",
        }
        agent = {
            "actionRequired": True,
            "options": [
                _option(rbac=123),
                _option(title="Second option", rbac={"namespaceScoped": [dict(valid_ns)]}),
            ],
        }
        status = build_status(
            "AnalysisResult",
            agent,
            started_at=_dt(),
            completed_at=_dt(),
        )
        assert "rbac" not in status["options"][0]
        assert status["options"][0]["title"] == "Restart deployment"
        assert status["options"][1]["rbac"]["namespaceScoped"] == [valid_ns]

    def test_malformed_scope_value_dropped_sibling_scope_survives(self) -> None:
        """Full CRD audit: scope lists are type: array; a null scope is not
        stripped by _strip_empty_values and would reject the whole patch.
        The malformed scope key is dropped; the sibling scope survives."""
        valid_cluster = {
            "apiGroups": [""],
            "resources": ["nodes"],
            "verbs": ["get"],
            "justification": "oc get nodes for diagnosis",
        }
        agent = {
            "actionRequired": True,
            "options": [
                _option(
                    rbac={
                        "namespaceScoped": None,
                        "clusterScoped": [valid_cluster],
                    }
                ),
            ],
        }
        status = build_status(
            "AnalysisResult",
            agent,
            started_at=_dt(),
            completed_at=_dt(),
        )
        assert "namespaceScoped" not in status["options"][0]["rbac"]
        assert status["options"][0]["rbac"]["clusterScoped"] == [valid_cluster]

    def test_valid_rbac_rules_survive_untouched(self) -> None:
        """Well-formed rules are preserved exactly."""
        rule = {
            "apiGroups": ["apps"],
            "resources": ["deployments"],
            "verbs": ["patch"],
            "justification": "kubectl patch deployment/foo",
        }
        agent = {
            "actionRequired": True,
            "options": [
                _option(rbac={"namespaceScoped": [dict(rule, namespace="prod")]}),
            ],
        }
        status = build_status(
            "AnalysisResult",
            agent,
            started_at=_dt(),
            completed_at=_dt(),
        )
        assert status["options"][0]["rbac"]["namespaceScoped"] == [dict(rule, namespace="prod")]
