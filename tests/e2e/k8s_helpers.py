"""Shared read-only Kubernetes helpers for Sandbox E2E."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from kubernetes.client import CoreV1Api  # type: ignore[import-untyped]
from urllib3.exceptions import MaxRetryError, NewConnectionError, ProtocolError
from urllib3.exceptions import TimeoutError as Urllib3TimeoutError

logger = logging.getLogger(__name__)
_READ_TIMEOUT = (3.0, 10.0)
_TRANSIENT = (TimeoutError, ConnectionError, Urllib3TimeoutError, NewConnectionError, ProtocolError)


def read_kubernetes[T](
    read: Callable[..., T], *, request_timeout: tuple[float, float] | None = None, **kwargs: Any
) -> T:
    """Retry a Kubernetes read, not its assertions or any surrounding workflow."""
    for attempt in range(1, 4):
        try:
            return read(_request_timeout=request_timeout or _READ_TIMEOUT, **kwargs)
        except (*_TRANSIENT, MaxRetryError) as exc:
            cause = exc.reason if isinstance(exc, MaxRetryError) else exc
            if not isinstance(cause, _TRANSIENT):
                raise
            logger.warning(
                "Kubernetes read failed on attempt %d/3: %s", attempt, type(cause).__name__
            )
            if attempt == 3:
                raise
            time.sleep(0.25 * 2 ** (attempt - 1))
    raise AssertionError("Kubernetes read retry loop did not return or raise")


def read_pod_logs(
    core_api: CoreV1Api,
    *,
    namespace: str,
    name: str,
    tail_lines: int | None = 200,
    timestamps: bool = False,
    request_timeout: tuple[float, float] | None = None,
) -> str:
    """Decode actual log bytes, not the SDK's str(bytes) representation."""
    with core_api.read_namespaced_pod_log(
        name=name,
        namespace=namespace,
        tail_lines=tail_lines,
        timestamps=timestamps,
        _preload_content=False,
        **({"_request_timeout": request_timeout} if request_timeout is not None else {}),
    ) as response:
        return response.data.decode("utf-8", errors="replace")  # type: ignore[no-any-return]
