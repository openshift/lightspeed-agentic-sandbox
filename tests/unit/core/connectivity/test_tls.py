"""Tests for shared provider-egress TLS configuration."""

from __future__ import annotations

import ssl
from typing import Any, cast
from unittest.mock import Mock

import pytest

from lightspeed_agent_core.connectivity import tls  # type: ignore[import-untyped]


def test_httpx_factories_use_shared_ssl_context(monkeypatch: pytest.MonkeyPatch) -> None:
    context = ssl.create_default_context()
    monkeypatch.setattr(tls, "get_ssl_context", lambda: context)

    sync_client = tls.create_http_client()
    async_client = tls.create_async_http_client()
    try:
        assert cast(Any, sync_client._transport)._pool._ssl_context is context
        assert cast(Any, async_client._transport)._pool._ssl_context is context
    finally:
        sync_client.close()
        awaitable = async_client.aclose()
        import asyncio

        asyncio.run(awaitable)


def test_create_ssl_context_applies_tls13_ciphersuites_when_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = Mock()
    context.set_ciphersuites = Mock()
    monkeypatch.setattr(tls.ssl, "create_default_context", lambda **_: context)
    config = tls.TLSConfig(
        None,
        ssl.TLSVersion.TLSv1_2,
        ("ECDHE-RSA-AES128-GCM-SHA256", "TLS_AES_128_GCM_SHA256"),
        None,
    )

    tls.create_ssl_context(config)

    context.set_ciphers.assert_called_once_with("ECDHE-RSA-AES128-GCM-SHA256")
    context.set_ciphersuites.assert_called_once_with("TLS_AES_128_GCM_SHA256")


def test_create_ssl_context_rejects_invalid_tls13_ciphersuites(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = Mock()
    context.set_ciphersuites.side_effect = ssl.SSLError("invalid cipher suite")
    monkeypatch.setattr(tls.ssl, "create_default_context", lambda **_: context)
    config = tls.TLSConfig(None, None, ("TLS_AES_128_GCM_SHA256",), None)

    with pytest.raises(ValueError, match=r"Invalid TLS 1\.3 cipher suite"):
        tls.create_ssl_context(config)


def test_create_ssl_context_warns_when_tls13_cipher_configuration_is_unavailable(
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = tls.TLSConfig(None, ssl.TLSVersion.TLSv1_3, ("TLS_AES_128_GCM_SHA256",), None)

    with caplog.at_level("WARNING", logger="lightspeed_agent_core.connectivity.tls"):
        tls.create_ssl_context(config)

    assert "TLS 1.3 cipher suites cannot be configured" in caplog.text


def test_create_ssl_context_applies_minimum_version() -> None:
    config = tls.TLSConfig(None, ssl.TLSVersion.TLSv1_2, (), None)

    context = tls.create_ssl_context(config)

    assert context.minimum_version == ssl.TLSVersion.TLSv1_2
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname
