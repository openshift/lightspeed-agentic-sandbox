"""Tests for Result CR publishing and sandbox termination log."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import pytest
from kubernetes import config as k8s_config  # type: ignore[import-untyped]
from kubernetes.client.exceptions import ApiException  # type: ignore[import-untyped]

from lightspeed_agentic.publish_results.publish import (
    K8S_REQUEST_TIMEOUT,
    MAX_TERMINATION_LOG_BYTES,
    PublishError,
    _default_api,
    publish_agent_result,
    publish_result_cr,
    step_from_result_kind,
    step_from_result_template,
    write_termination_log,
)

_TEMPLATE: dict = {
    "apiVersion": "agentic.openshift.io/v1alpha1",
    "kind": "AnalysisResult",
    "metadata": {
        "name": "run-analysis-1",
        "namespace": "openshift-lightspeed",
        "labels": {"agentic.openshift.io/run": "uid"},
    },
    "spec": {"agenticRunName": "run"},
}

_STATUS: dict = {
    "conditions": [{"type": "Completed", "status": "True", "reason": "Succeeded"}],
    "options": [{"title": "fix"}],
}

_AGENT_OUTPUT: dict = {
    "actionRequired": True,
    "options": [{"title": "fix"}],
    "diagnosis": {"summary": "s", "rootCause": "r"},
}


def _api() -> MagicMock:
    return MagicMock()


def _dt() -> datetime:
    return datetime(2026, 8, 15, 12, 30, 0, tzinfo=UTC)


class TestPublishResultCR:
    def test_create_then_update_status(self) -> None:
        api = _api()
        api.create_namespaced_custom_object.return_value = {
            "metadata": {"resourceVersion": "12345"},
        }
        publish_result_cr(_TEMPLATE, _STATUS, api=api)

        api.create_namespaced_custom_object.assert_called_once()
        create_kwargs = api.create_namespaced_custom_object.call_args.kwargs
        assert create_kwargs["group"] == "agentic.openshift.io"
        assert create_kwargs["version"] == "v1alpha1"
        assert create_kwargs["plural"] == "analysisresults"
        assert create_kwargs["namespace"] == "openshift-lightspeed"
        assert create_kwargs["_request_timeout"] == K8S_REQUEST_TIMEOUT
        assert "status" not in create_kwargs["body"]

        api.replace_namespaced_custom_object_status.assert_called_once_with(
            group="agentic.openshift.io",
            version="v1alpha1",
            namespace="openshift-lightspeed",
            plural="analysisresults",
            name="run-analysis-1",
            body={
                "apiVersion": "agentic.openshift.io/v1alpha1",
                "kind": "AnalysisResult",
                "metadata": {
                    "name": "run-analysis-1",
                    "namespace": "openshift-lightspeed",
                    "resourceVersion": "12345",
                },
                "status": _STATUS,
            },
            _request_timeout=K8S_REQUEST_TIMEOUT,
        )

    def test_create_conflict_still_updates_status(self) -> None:
        api = _api()
        api.create_namespaced_custom_object.side_effect = ApiException(
            status=409,
            reason="AlreadyExists",
        )
        api.get_namespaced_custom_object.return_value = {
            **_TEMPLATE,
            "metadata": {**_TEMPLATE["metadata"], "resourceVersion": "67890"},
        }

        publish_result_cr(_TEMPLATE, _STATUS, api=api)

        api.get_namespaced_custom_object.assert_called_once()
        api.replace_namespaced_custom_object_status.assert_called_once_with(
            group="agentic.openshift.io",
            version="v1alpha1",
            namespace="openshift-lightspeed",
            plural="analysisresults",
            name="run-analysis-1",
            body={
                "apiVersion": "agentic.openshift.io/v1alpha1",
                "kind": "AnalysisResult",
                "metadata": {
                    "name": "run-analysis-1",
                    "namespace": "openshift-lightspeed",
                    "resourceVersion": "67890",
                },
                "status": _STATUS,
            },
            _request_timeout=K8S_REQUEST_TIMEOUT,
        )

    @pytest.mark.parametrize(
        ("kind", "run_name"), [("ExecutionResult", "run"), ("AnalysisResult", "other")]
    )
    def test_create_conflict_does_not_update_mismatched_result(
        self, kind: str, run_name: str
    ) -> None:
        api = _api()
        api.create_namespaced_custom_object.side_effect = ApiException(status=409)
        api.get_namespaced_custom_object.return_value = {
            **_TEMPLATE,
            "kind": kind,
            "metadata": {**_TEMPLATE["metadata"], "resourceVersion": "67890"},
            "spec": {"agenticRunName": run_name},
        }
        with pytest.raises(PublishError, match="could not confirm"):
            publish_result_cr(_TEMPLATE, _STATUS, api=api)
        api.replace_namespaced_custom_object_status.assert_not_called()

    def test_create_conflict_rejects_recreated_run_with_same_name(self) -> None:
        owner = {"kind": "AgenticRun", "name": "run", "uid": "current"}
        template = {
            **_TEMPLATE,
            "metadata": {**_TEMPLATE["metadata"], "ownerReferences": [owner]},
        }
        api = _api()
        api.create_namespaced_custom_object.side_effect = ApiException(status=409)
        api.get_namespaced_custom_object.return_value = {
            **template,
            "metadata": {
                **template["metadata"],
                "resourceVersion": "67890",
                "ownerReferences": [{**owner, "uid": "previous"}],
            },
        }
        with pytest.raises(PublishError, match="Result run or step mismatch"):
            publish_result_cr(template, _STATUS, api=api)
        api.create_namespaced_custom_object.assert_called_once()
        api.replace_namespaced_custom_object_status.assert_not_called()

    def test_create_error_raises_publish_error(self) -> None:
        api = _api()
        api.create_namespaced_custom_object.side_effect = ApiException(
            status=403,
            reason="Forbidden",
        )

        with pytest.raises(PublishError, match=r"create analysisresults.*403 Forbidden"):
            publish_result_cr(_TEMPLATE, _STATUS, api=api)

        api.replace_namespaced_custom_object_status.assert_not_called()

    def test_create_error_without_reason_uses_body(self) -> None:
        api = _api()
        exc = ApiException(status=403, reason=None)
        exc.body = "forbidden"
        api.create_namespaced_custom_object.side_effect = exc

        with pytest.raises(PublishError, match=r"create analysisresults.*403 forbidden"):
            publish_result_cr(_TEMPLATE, _STATUS, api=api)

    def test_update_error_raises_publish_error(self) -> None:
        api = _api()
        api.replace_namespaced_custom_object_status.side_effect = ApiException(
            status=500,
            reason="Error",
        )

        with pytest.raises(PublishError, match="update status"):
            publish_result_cr(_TEMPLATE, _STATUS, api=api)

    @pytest.mark.parametrize(
        "outcome", ["landed", "missing", "wrong-run", "wrong-step", "lookup-timeout"]
    )
    def test_create_timeout_confirms_existing_result(self, outcome: str) -> None:
        from urllib3.exceptions import ReadTimeoutError

        api = _api()
        api.create_namespaced_custom_object.side_effect = ReadTimeoutError(
            None, "/apis/", "Read timed out"
        )
        api.get_namespaced_custom_object.return_value = {
            **_TEMPLATE,
            "kind": "ExecutionResult" if outcome == "wrong-step" else _TEMPLATE["kind"],
            "metadata": {**_TEMPLATE["metadata"], "resourceVersion": "confirmed"},
            "spec": {"agenticRunName": "other" if outcome == "wrong-run" else "run"},
        }
        if outcome == "missing":
            api.get_namespaced_custom_object.side_effect = ApiException(status=404)
        if outcome == "lookup-timeout":
            api.get_namespaced_custom_object.side_effect = ReadTimeoutError(None, "/", "private")
        if outcome == "landed":
            publish_result_cr(_TEMPLATE, _STATUS, api=api)
            update = api.replace_namespaced_custom_object_status
            update.assert_called_once()
            assert update.call_args.kwargs["body"]["metadata"]["resourceVersion"] == "confirmed"
        else:
            with pytest.raises(
                PublishError, match=r"create analysisresults.*could not confirm"
            ) as caught:
                publish_result_cr(_TEMPLATE, _STATUS, api=api)
            expected_detail = {
                "missing": "Result not found (HTTP 404)",
                "wrong-run": "Result run or step mismatch",
                "wrong-step": "Result run or step mismatch",
                "lookup-timeout": "lookup transport failure (ReadTimeoutError)",
            }
            assert expected_detail[outcome] in str(caught.value)
            assert "private" not in str(caught.value)
            api.replace_namespaced_custom_object_status.assert_not_called()
        api.create_namespaced_custom_object.assert_called_once()
        api.get_namespaced_custom_object.assert_called_once()

    @pytest.mark.parametrize("landed", [True, False])
    @pytest.mark.parametrize("status_error", ["timeout", "conflict"])
    def test_ambiguous_status_update_checks_stored_status_without_retrying_write(
        self, status_error: str, *, landed: bool
    ) -> None:
        from urllib3.exceptions import ReadTimeoutError

        api = _api()
        api.create_namespaced_custom_object.return_value = {"metadata": {"resourceVersion": "1"}}
        api.replace_namespaced_custom_object_status.side_effect = (
            ApiException(status=409, reason="Conflict")
            if status_error == "conflict"
            else ReadTimeoutError(None, "/", "timeout")
        )
        api.get_namespaced_custom_object.return_value = {
            **_TEMPLATE,
            "metadata": {**_TEMPLATE["metadata"], "resourceVersion": "2"},
            "status": _STATUS if landed else {**_STATUS, "options": []},
        }
        if landed:
            publish_result_cr(_TEMPLATE, _STATUS, api=api)
        else:
            with pytest.raises(PublishError, match="intended status was not confirmed"):
                publish_result_cr(_TEMPLATE, _STATUS, api=api)
        api.create_namespaced_custom_object.assert_called_once()
        api.replace_namespaced_custom_object_status.assert_called_once()
        api.get_namespaced_custom_object.assert_called_once()

    def test_invalid_template_raises_value_error(self) -> None:
        bad_template = {"apiVersion": "agentic.openshift.io/v1alpha1", "kind": "Foo"}
        with pytest.raises(ValueError, match="unsupported kind"):
            publish_result_cr(bad_template, _STATUS, api=_api())


class TestPublishAgentResult:
    def test_builds_status_and_publishes(self) -> None:
        api = MagicMock()
        publish_agent_result(
            _TEMPLATE,
            _AGENT_OUTPUT,
            started_at=_dt(),
            completed_at=_dt(),
            api=api,
        )

        api.create_namespaced_custom_object.assert_called_once()
        update_kwargs = api.replace_namespaced_custom_object_status.call_args.kwargs
        status = update_kwargs["body"]["status"]
        assert status["options"] == _AGENT_OUTPUT["options"]
        assert status["actionRequired"] == "True"
        assert status["conditions"][1]["reason"] == "Succeeded"

    def test_step_limit_advisory_preserves_success(self) -> None:
        api = MagicMock()
        publish_agent_result(
            _TEMPLATE,
            _AGENT_OUTPUT,
            started_at=_dt(),
            completed_at=_dt(),
            step_limit_recovered=True,
            api=api,
        )
        status = api.replace_namespaced_custom_object_status.call_args.kwargs["body"]["status"]
        conditions = {condition["type"]: condition for condition in status["conditions"]}
        assert conditions["Completed"]["reason"] == "Succeeded"
        assert conditions["ResultMayBeIncomplete"]["status"] == "True"
        assert conditions["ResultMayBeIncomplete"]["reason"] == "StepLimitReached"
        assert status["options"] == _AGENT_OUTPUT["options"]

    def test_token_usage_propagated_to_status(self) -> None:
        api = MagicMock()
        publish_agent_result(
            _TEMPLATE,
            _AGENT_OUTPUT,
            started_at=_dt(),
            completed_at=_dt(),
            input_tokens=1000,
            output_tokens=400,
            api=api,
        )
        status = api.replace_namespaced_custom_object_status.call_args.kwargs["body"]["status"]
        assert status["tokenUsage"] == {"inputTokens": 1000, "outputTokens": 400}

    def test_extended_token_usage_propagated_to_status(self) -> None:
        api = MagicMock()
        publish_agent_result(
            _TEMPLATE,
            _AGENT_OUTPUT,
            started_at=_dt(),
            completed_at=_dt(),
            input_tokens=1000,
            output_tokens=400,
            reasoning_tokens=90,
            tool_tokens=250,
            peak_input_tokens=900,
            response_model="served-model",
            api=api,
        )
        status = api.replace_namespaced_custom_object_status.call_args.kwargs["body"]["status"]
        assert status["tokenUsage"] == {
            "inputTokens": 1000,
            "outputTokens": 400,
            "reasoningTokens": 90,
            "toolTokens": 250,
            "peakInputTokens": 900,
            "model": "served-model",
        }

    def test_missing_kind_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="missing kind"):
            publish_agent_result(
                {"apiVersion": "agentic.openshift.io/v1alpha1"},
                _AGENT_OUTPUT,
                started_at=_dt(),
                completed_at=_dt(),
                api=MagicMock(),
            )


class TestWriteTerminationLog:
    def test_writes_message(self, tmp_path) -> None:
        path = tmp_path / "termination-log"
        write_termination_log("sandbox input read failed", path=str(path))
        assert path.read_text(encoding="utf-8") == "sandbox input read failed"

    def test_truncates_to_max_bytes(self, tmp_path) -> None:
        path = tmp_path / "termination-log"
        write_termination_log("x" * 5000, path=str(path))
        assert len(path.read_bytes()) == MAX_TERMINATION_LOG_BYTES

    def test_truncates_on_utf8_boundary(self, tmp_path) -> None:
        path = tmp_path / "termination-log"
        # U+1F600 (😀) is 4 bytes; place one at the truncation edge.
        prefix = "a" * (MAX_TERMINATION_LOG_BYTES - 3)
        write_termination_log(prefix + "😀", path=str(path))
        data = path.read_bytes()
        assert len(data) <= MAX_TERMINATION_LOG_BYTES
        assert data.decode("utf-8") == prefix

    def test_write_failure_does_not_raise(self, tmp_path) -> None:
        path = tmp_path / "dir"
        path.mkdir()
        write_termination_log("readiness failed", path=str(path))


class TestDefaultApi:
    def test_in_cluster_failure_raises_without_kubeconfig_fallback(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.0.0.1")
        with (
            patch.object(
                k8s_config,
                "load_incluster_config",
                side_effect=k8s_config.ConfigException("no token"),
            ),
            patch.object(k8s_config, "load_kube_config") as load_kube,
            pytest.raises(PublishError, match="in-cluster Kubernetes config unavailable"),
        ):
            _default_api()
        load_kube.assert_not_called()

    def test_outside_cluster_falls_back_to_kubeconfig(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
        with (
            patch.object(
                k8s_config,
                "load_incluster_config",
                side_effect=k8s_config.ConfigException("not in cluster"),
            ),
            patch.object(k8s_config, "load_kube_config") as load_kube,
            patch(
                "lightspeed_agentic.publish_results.publish.CustomObjectsApi",
                return_value=MagicMock(),
            ),
        ):
            _default_api()
        load_kube.assert_called_once()

    def test_outside_cluster_kubeconfig_failure_raises_publish_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
        with (
            patch.object(
                k8s_config,
                "load_incluster_config",
                side_effect=k8s_config.ConfigException("not in cluster"),
            ),
            patch.object(
                k8s_config,
                "load_kube_config",
                side_effect=k8s_config.ConfigException("no kubeconfig"),
            ),
            pytest.raises(PublishError, match="local kubeconfig unavailable"),
        ):
            _default_api()


def test_default_publisher_does_not_replay_status_put() -> None:
    """Drive the real SDK and urllib3 retry machinery without a network connection."""
    import json

    from kubernetes.client import Configuration  # type: ignore[import-untyped]
    from urllib3 import HTTPConnectionPool, HTTPResponse
    from urllib3.exceptions import ReadTimeoutError

    requests = []
    stored = {**_TEMPLATE, "metadata": {**_TEMPLATE["metadata"], "resourceVersion": "1"}}

    def send(_pool, _conn, method, url, **kwargs):
        requests.append(method)
        if method == "PUT":
            stored["status"] = json.loads(kwargs["body"])["status"]
            stored["metadata"]["resourceVersion"] = "2"
            raise ReadTimeoutError(None, url, "lost status response")
        return HTTPResponse(
            body=json.dumps(stored).encode(),
            status=201 if method == "POST" else 200,
            headers={"Content-Type": "application/json"},
        )

    configuration = Configuration(host="http://localhost")
    configuration.proxy = None
    with (
        patch.object(k8s_config, "load_incluster_config"),
        patch.object(Configuration, "get_default_copy", return_value=configuration),
        patch.object(HTTPConnectionPool, "_make_request", new=send),
    ):
        publish_result_cr(_TEMPLATE, _STATUS)

    assert requests == ["POST", "PUT", "GET"]
    assert stored["status"] == _STATUS


class TestStepFromResultKind:
    def test_maps_all_result_kinds(self) -> None:
        assert step_from_result_kind("AnalysisResult") == "analysis"
        assert step_from_result_kind("ExecutionResult") == "execution"
        assert step_from_result_kind("VerificationResult") == "verification"
        assert step_from_result_kind("EscalationResult") == "escalation"

    def test_template_uses_kind(self) -> None:
        step = step_from_result_template({"kind": "EscalationResult"})
        assert step == "escalation"

    def test_unknown_kind_raises(self) -> None:
        with pytest.raises(ValueError, match="unsupported Result kind"):
            step_from_result_kind("UnknownResult")
