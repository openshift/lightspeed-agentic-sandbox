"""Shared provider-egress TLS contexts and HTTP client factories."""

from __future__ import annotations

import dataclasses
import logging
import ssl
from pathlib import Path
from typing import Any, Final

import httpx

_TLS13_CIPHER_NAMES: Final = frozenset(
    {
        "TLS_AES_128_CCM_SHA256",
        "TLS_AES_128_CCM_8_SHA256",
        "TLS_AES_128_GCM_SHA256",
        "TLS_AES_256_GCM_SHA384",
        "TLS_CHACHA20_POLY1305_SHA256",
    }
)
_LOGGER = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class TLSConfig:
    """Resolved TLS settings and an optional CA bundle path."""

    profile: str | None
    min_version: ssl.TLSVersion | None
    cipher_suites: tuple[str, ...]
    ca_bundle_path: Path | None = None
    ssl_context: ssl.SSLContext | None = None


_runtime_ssl_context: ssl.SSLContext | None = None


def get_ssl_context() -> ssl.SSLContext:
    """Return the startup TLS context, or platform defaults for direct use."""
    if _runtime_ssl_context is None:
        return ssl.create_default_context()
    return _runtime_ssl_context


def set_ssl_context(context: ssl.SSLContext | None) -> None:
    """Set the process-wide context for future clients; None restores platform defaults.

    Call during host startup, before constructing provider clients. Existing clients
    keep the context they were created with.
    """
    global _runtime_ssl_context
    _runtime_ssl_context = context


def create_http_client(**kwargs: Any) -> httpx.Client:
    """Create a synchronous HTTPX client using the shared TLS context."""
    return httpx.Client(verify=get_ssl_context(), **kwargs)


def create_async_http_client(
    headers: dict[str, str] | None = None,
    timeout: httpx.Timeout | None = None,
    auth: httpx.Auth | None = None,
    **kwargs: Any,
) -> httpx.AsyncClient:
    """Create an asynchronous HTTPX client using the shared TLS context."""
    return httpx.AsyncClient(
        verify=get_ssl_context(),
        headers=headers,
        timeout=timeout,
        auth=auth,
        **kwargs,
    )


def create_ssl_context(config: TLSConfig) -> ssl.SSLContext:
    """Create a certificate-verifying context from resolved TLS settings."""
    context = (
        ssl.create_default_context(cafile=str(config.ca_bundle_path))
        if config.ca_bundle_path is not None
        else ssl.create_default_context()
    )
    if config.min_version is not None:
        context.minimum_version = config.min_version

    tls13_ciphers = [cipher for cipher in config.cipher_suites if cipher in _TLS13_CIPHER_NAMES]
    legacy_ciphers = [
        cipher for cipher in config.cipher_suites if cipher not in _TLS13_CIPHER_NAMES
    ]
    if legacy_ciphers:
        try:
            context.set_ciphers(":".join(legacy_ciphers))
        except ssl.SSLError as exc:
            raise ValueError("Invalid TLS cipher suite configuration") from exc
        _LOGGER.info("Applied TLS 1.2-and-earlier cipher suites: %s", legacy_ciphers)

    if tls13_ciphers:
        set_ciphersuites = getattr(context, "set_ciphersuites", None)
        if set_ciphersuites is None:
            _LOGGER.warning(
                "TLS 1.3 cipher suites cannot be configured by this Python SSL runtime; "
                "leaving the runtime TLS 1.3 defaults enabled: %s",
                tls13_ciphers,
            )
        else:
            try:
                set_ciphersuites(":".join(tls13_ciphers))
            except (ssl.SSLError, ValueError) as exc:
                raise ValueError("Invalid TLS 1.3 cipher suite configuration") from exc
            _LOGGER.info("Applied TLS 1.3 cipher suites: %s", tls13_ciphers)
    return context
