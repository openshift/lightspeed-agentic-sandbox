"""Publish Result CRs to the cluster and report sandbox infrastructure failures."""

from __future__ import annotations

import copy
import logging
import os
from datetime import datetime
from typing import Any, NoReturn

from kubernetes import config  # type: ignore[import-untyped]
from kubernetes.client import (  # type: ignore[import-untyped]
    ApiClient,
    Configuration,
    CustomObjectsApi,
)
from kubernetes.client.exceptions import ApiException  # type: ignore[import-untyped]
from urllib3.exceptions import MaxRetryError
from urllib3.exceptions import TimeoutError as Urllib3TimeoutError

from lightspeed_agentic.publish_results.status import build_status

logger = logging.getLogger(__name__)

CRD_GROUP = "agentic.openshift.io"
CRD_VERSION = "v1alpha1"

TERMINATION_LOG_PATH = "/dev/termination-log"
MAX_TERMINATION_LOG_BYTES = 4096

K8S_CONNECT_TIMEOUT_SEC = 5.0
K8S_READ_TIMEOUT_SEC = 60.0
K8S_REQUEST_TIMEOUT = (K8S_CONNECT_TIMEOUT_SEC, K8S_READ_TIMEOUT_SEC)
K8S_CONFIRM_TIMEOUT = (2.0, 3.0)

_KIND_TO_PLURAL: dict[str, str] = {
    "AnalysisResult": "analysisresults",
    "ExecutionResult": "executionresults",
    "VerificationResult": "verificationresults",
    "EscalationResult": "escalationresults",
}

_KIND_TO_STEP: dict[str, str] = {
    "AnalysisResult": "analysis",
    "ExecutionResult": "execution",
    "VerificationResult": "verification",
    "EscalationResult": "escalation",
}


def step_from_result_kind(kind: str) -> str:
    """Map Result CR kind to workflow step (analysis, execution, …)."""
    step = _KIND_TO_STEP.get(kind)
    if step is None:
        msg = f"unsupported Result kind: {kind!r}"
        raise ValueError(msg)
    return step


def step_from_result_template(template: dict[str, Any]) -> str:
    """Resolve workflow step from ``result-template.kind``."""
    kind = template.get("kind")
    if not isinstance(kind, str):
        msg = "result-template missing kind"
        raise ValueError(msg)
    return step_from_result_kind(kind)


class PublishError(Exception):
    """Result CR could not be created or status could not be patched."""


def write_termination_log(message: str, *, path: str = TERMINATION_LOG_PATH) -> None:
    """Write a human-readable error to the container termination log (spec B6).

    Content is truncated to 4096 bytes so Kubernetes can surface it on
    pod.status.containerStatuses[].state.terminated.message.
    """
    data = _truncate_utf8_message(message, MAX_TERMINATION_LOG_BYTES)
    try:
        with open(path, "wb") as log_file:
            log_file.write(data)
    except OSError as exc:
        logger.warning("could not write termination log to %s: %s", path, exc)


def _truncate_utf8_message(message: str, max_bytes: int) -> bytes:
    """Encode and truncate without splitting a multi-byte UTF-8 character."""
    encoded = message.encode("utf-8")
    if len(encoded) <= max_bytes:
        return encoded

    result = bytearray()
    for char in message:
        piece = char.encode("utf-8")
        if len(result) + len(piece) > max_bytes:
            break
        result.extend(piece)
    return bytes(result)


def _api_error_detail(exc: ApiException) -> str:
    """Human-readable detail from a Kubernetes API error."""
    parts: list[str] = []
    if exc.reason:
        parts.append(str(exc.reason))
    if exc.body:
        body = exc.body
        if isinstance(body, bytes):
            body = body.decode("utf-8", errors="replace")
        parts.append(str(body))
    return "; ".join(parts) if parts else "unknown error"


def _raise_publish_error(operation: str, path: str, exc: BaseException) -> NoReturn:
    """Raise PublishError for a failed Kubernetes API call."""
    if isinstance(exc, ApiException):
        raise PublishError(f"{operation} {path}: {exc.status} {_api_error_detail(exc)}") from exc
    if isinstance(exc, Urllib3TimeoutError | MaxRetryError):
        raise PublishError(f"{operation} {path}: request timed out") from exc
    raise exc


def _is_ambiguous_timeout(exc: BaseException) -> bool:
    return (
        isinstance(exc, Urllib3TimeoutError)
        or (isinstance(exc, MaxRetryError) and isinstance(exc.reason, Urllib3TimeoutError))
        or (isinstance(exc, ApiException) and exc.status == 504)
    )


def publish_agent_result(
    template: dict[str, Any],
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
    step_limit_recovered: bool = False,
    api: CustomObjectsApi | None = None,
) -> None:
    """Assemble status from schema-driven agent output and publish the Result CR."""
    kind = template.get("kind")
    if not isinstance(kind, str):
        msg = "result-template missing kind"
        raise ValueError(msg)

    status = build_status(
        kind,
        agent_output,
        failure_reason=failure_reason,
        started_at=started_at,
        completed_at=completed_at,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        tool_tokens=tool_tokens,
        peak_input_tokens=peak_input_tokens,
        response_model=response_model,
        timed_out=timed_out,
    )
    if step_limit_recovered:
        status["conditions"].append(
            {
                "type": "ResultMayBeIncomplete",
                "status": "True",
                "reason": "StepLimitReached",
                "message": "The agent reached its step limit. This result may be incomplete.",
                "lastTransitionTime": status["conditions"][-1]["lastTransitionTime"],
            }
        )
    publish_result_cr(template, status, api=api)


def publish_result_cr(
    template: dict[str, Any],
    status: dict[str, Any],
    *,
    api: CustomObjectsApi | None = None,
) -> None:
    """Create a Result CR from template (metadata + spec) and update its status.

    After a conflict or ambiguous timeout, verify that the existing Result
    belongs to this run and step before updating its status.
    """
    location = _parse_template(template)
    group, version, plural, namespace, name = location
    client = api if api is not None else _default_api()
    body = _create_body(template)

    try:
        created = client.create_namespaced_custom_object(
            group=group,
            version=version,
            namespace=namespace,
            plural=plural,
            body=body,
            _request_timeout=K8S_REQUEST_TIMEOUT,
        )
        resource_version = created["metadata"]["resourceVersion"]
    except (ApiException, Urllib3TimeoutError, MaxRetryError) as exc:
        path = _kind_path(plural, namespace, name)
        if isinstance(exc, ApiException) and exc.status == 409:
            reason = "already exists"
        elif _is_ambiguous_timeout(exc):
            reason = "request timed out"
        else:
            _raise_publish_error("create", path, exc)

        existing = _confirm_result(
            client=client, location=location, expected=body, operation="create", reason=reason
        )
        resource_version = existing["metadata"]["resourceVersion"]

    status_body = {
        "apiVersion": f"{group}/{version}",
        "kind": template["kind"],
        "metadata": {
            "name": name,
            "namespace": namespace,
            "resourceVersion": resource_version,
        },
        "status": status,
    }
    try:
        client.replace_namespaced_custom_object_status(
            group=group,
            version=version,
            namespace=namespace,
            plural=plural,
            name=name,
            body=status_body,
            _request_timeout=K8S_REQUEST_TIMEOUT,
        )
    except (ApiException, Urllib3TimeoutError, MaxRetryError) as exc:
        path = _kind_path(plural, namespace, name)
        # The HTTP client can replay a PUT after a lost response, then get a
        # conflict because the first write already advanced resourceVersion.
        if isinstance(exc, ApiException) and exc.status == 409:
            reason = "conflict"
        elif _is_ambiguous_timeout(exc):
            reason = "request timed out"
        else:
            _raise_publish_error("update status", path, exc)
        existing = _confirm_result(
            client=client,
            location=location,
            expected=body,
            operation="update status",
            reason=reason,
        )
        stored_status = existing.get("status")
        if not isinstance(stored_status, dict) or any(
            field not in stored_status or stored_status[field] != value
            for field, value in status.items()
        ):
            raise PublishError(
                f"update status {path}: {reason}; intended status was not confirmed"
            ) from exc


def _default_api() -> CustomObjectsApi:
    """Build a CustomObjectsApi from in-cluster config or local kubeconfig.

    Inside a Kubernetes pod, only in-cluster config is used. A stray kubeconfig
    on disk MUST NOT be consulted — that could target the wrong cluster.
    """
    in_cluster = bool(os.environ.get("KUBERNETES_SERVICE_HOST"))
    try:
        config.load_incluster_config()
    except config.ConfigException as exc:
        if in_cluster:
            raise PublishError(f"in-cluster Kubernetes config unavailable: {exc}") from exc
        try:
            config.load_kube_config()
        except config.ConfigException as kube_exc:
            raise PublishError(f"local kubeconfig unavailable: {kube_exc}") from kube_exc
    configuration = Configuration.get_default_copy()
    # Confirm ambiguous writes by reading the Result, not by replaying the request.
    configuration.retries = 0
    return CustomObjectsApi(ApiClient(configuration=configuration))


def _confirm_result(
    *,
    client: CustomObjectsApi,
    location: tuple[str, str, str, str, str],
    expected: dict[str, Any],
    operation: str,
    reason: str,
) -> dict[str, Any]:
    """Read back an owned Result and report lookup failures without raw response bodies."""
    _, _, plural, namespace, name = location
    try:
        return _get_owned_result(client=client, location=location, expected=expected)
    except (ApiException, Urllib3TimeoutError, MaxRetryError, PublishError) as exc:
        if isinstance(exc, PublishError):
            detail = str(exc)
        elif isinstance(exc, ApiException):
            detail = (
                "Result not found (HTTP 404)"
                if exc.status == 404
                else f"lookup failed (HTTP {exc.status})"
            )
        else:
            detail = f"lookup transport failure ({type(exc).__name__})"
        raise PublishError(
            f"{operation} {_kind_path(plural, namespace, name)}: {reason}; "
            f"could not confirm Result publication: {detail}"
        ) from exc


def _get_owned_result(
    *, client: CustomObjectsApi, location: tuple[str, str, str, str, str], expected: dict[str, Any]
) -> dict[str, Any]:
    """Fetch an existing Result and verify identity before trusting its status or version."""
    group, version, plural, namespace, name = location
    obj = client.get_namespaced_custom_object(
        group=group,
        version=version,
        namespace=namespace,
        plural=plural,
        name=name,
        _request_timeout=K8S_CONFIRM_TIMEOUT,
    )
    if not isinstance(obj, dict):
        raise PublishError(f"get {plural}/{namespace}/{name}: unexpected response type")
    metadata = obj.get("metadata")
    if not isinstance(metadata, dict):
        raise PublishError(f"get {plural}/{namespace}/{name}: missing metadata")
    expected_metadata = expected["metadata"]
    spec = obj.get("spec")
    expected_spec = expected.get("spec")
    run_name = expected_spec.get("agenticRunName") if isinstance(expected_spec, dict) else None
    owners = expected_metadata.get("ownerReferences", [])
    actual_owners = metadata.get("ownerReferences", [])
    if (
        obj.get("kind") != expected["kind"]
        or metadata.get("name") != name
        or metadata.get("namespace") != namespace
        or not isinstance(run_name, str)
        or not run_name
        or not isinstance(spec, dict)
        or spec.get("agenticRunName") != run_name
        or not isinstance(actual_owners, list)
        or any(owner not in actual_owners for owner in owners)
    ):
        raise PublishError(f"get {plural}/{namespace}/{name}: Result run or step mismatch")
    rv = metadata.get("resourceVersion")
    if not isinstance(rv, str) or not rv:
        raise PublishError(f"get {plural}/{namespace}/{name}: missing resourceVersion")
    return obj


def _parse_template(template: dict[str, Any]) -> tuple[str, str, str, str, str]:
    """Extract group, version, plural, namespace, and name from result-template."""
    api_version = template.get("apiVersion")
    if not isinstance(api_version, str) or "/" not in api_version:
        msg = "result-template missing valid apiVersion"
        raise ValueError(msg)

    group, version = api_version.split("/", 1)
    kind = template.get("kind")
    if not isinstance(kind, str) or kind not in _KIND_TO_PLURAL:
        msg = f"result-template has unsupported kind: {kind!r}"
        raise ValueError(msg)

    metadata = template.get("metadata")
    if not isinstance(metadata, dict):
        msg = "result-template missing metadata"
        raise ValueError(msg)

    name = metadata.get("name")
    namespace = metadata.get("namespace")
    if not isinstance(name, str) or not name:
        msg = "result-template metadata.name is required"
        raise ValueError(msg)
    if not isinstance(namespace, str) or not namespace:
        msg = "result-template metadata.namespace is required"
        raise ValueError(msg)

    return group, version, _KIND_TO_PLURAL[kind], namespace, name


def _create_body(template: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of the template without status for CR creation."""
    body = copy.deepcopy(template)
    body.pop("status", None)
    return body


def _kind_path(plural: str, namespace: str, name: str) -> str:
    """Format a plural/namespace/name path for error messages."""
    return f"{plural}/{namespace}/{name}"
