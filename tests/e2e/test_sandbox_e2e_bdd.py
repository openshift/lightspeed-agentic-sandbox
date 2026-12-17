"""pytest-bdd glue for sandbox E2E scenarios (probes, run error handling, context prefix)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from kubernetes.client import CustomObjectsApi  # type: ignore[import-untyped]
from kubernetes.client.exceptions import ApiException  # type: ignore[import-untyped]
from pytest_bdd import scenarios
from urllib3.exceptions import ReadTimeoutError

from lightspeed_agentic.publish_results.publish import PublishError, publish_agent_result
from tests.e2e.batch_runner import build_result_template
from tests.e2e.k8s_constants import CRD_GROUP, CRD_VERSION
from tests.e2e.suite_setup import BatchE2EConfig

pytestmark = pytest.mark.e2e

_FEATURES = Path(__file__).parent / "features"
scenarios((_FEATURES / "sandbox_e2e.feature").as_posix())


@pytest.mark.parametrize("landed", [True, False])
def test_result_status_response_loss(
    k8s_client: CustomObjectsApi,
    batch_e2e_config: BatchE2EConfig,
    monkeypatch: pytest.MonkeyPatch,
    *,
    landed: bool,
) -> None:
    """Read back a real Kubernetes Result after losing the status response at the SDK boundary."""
    run_id = uuid4().hex
    name = f"publication-{run_id}"
    namespace = batch_e2e_config.namespace
    template = build_result_template(
        namespace=namespace,
        result_name=name,
        run_uid=run_id,
        step="analysis",
        agentic_run_name=name,
        session_id=run_id,
    )
    replace = k8s_client.replace_namespaced_custom_object_status
    calls = 0

    def lose_response(**kwargs: Any) -> None:
        nonlocal calls
        calls += 1
        if landed:
            replace(**kwargs)
        raise ReadTimeoutError(None, "/status", "simulated lost status response")

    monkeypatch.setattr(k8s_client, "replace_namespaced_custom_object_status", lose_response)
    identity = {
        "group": CRD_GROUP,
        "version": CRD_VERSION,
        "namespace": namespace,
        "plural": "analysisresults",
        "name": name,
    }
    now = datetime.now(UTC)

    def publish() -> None:
        publish_agent_result(
            template,
            {"success": True, "diagnosis": {"summary": "status test", "rootCause": "test"}},
            started_at=now,
            completed_at=now,
            api=k8s_client,
        )

    try:
        if landed:
            publish()
            assert k8s_client.get_namespaced_custom_object(**identity)["status"]["conditions"]
        else:
            with pytest.raises(PublishError, match="intended status was not confirmed"):
                publish()
        assert calls == 1
    finally:
        try:
            k8s_client.delete_namespaced_custom_object(**identity)
        except ApiException as exc:
            if exc.status != 404:
                raise
