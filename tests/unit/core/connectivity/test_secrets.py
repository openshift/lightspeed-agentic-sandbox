"""Tests for reading mounted credential files."""

from pathlib import Path

from lightspeed_agent_core.connectivity.secrets import read_mounted_secret


def test_read_mounted_secret_returns_content(tmp_path: Path) -> None:
    secret = tmp_path / "key"
    secret.write_text("  secret-value  \n", encoding="utf-8")
    assert read_mounted_secret(secret) == "secret-value"


def test_read_mounted_secret_missing_returns_none(tmp_path: Path) -> None:
    assert read_mounted_secret(tmp_path / "missing") is None


def test_read_mounted_secret_empty_returns_none(tmp_path: Path) -> None:
    secret = tmp_path / "empty"
    secret.write_text("", encoding="utf-8")
    assert read_mounted_secret(secret) is None
