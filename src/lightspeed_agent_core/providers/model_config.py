"""Resolved provider configuration types for model routing."""

import dataclasses
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse


@dataclasses.dataclass(frozen=True)
class AnthropicCredentialSource:
    """Resolved direct-Anthropic credentials, hidden from configuration reprs."""

    api_key: str = dataclasses.field(default="", repr=False)
    auth_token: str | None = dataclasses.field(default=None, repr=False)


@dataclasses.dataclass(frozen=True)
class AzureApiKeyCredentialSource:
    """Resolved Azure API key, hidden from configuration reprs."""

    api_key: str = dataclasses.field(repr=False)


@dataclasses.dataclass(frozen=True)
class AzureEntraCredentialSource:
    """Resolved Azure service-principal values; SDK credentials are created later."""

    tenant_id: str = dataclasses.field(repr=False)
    client_id: str = dataclasses.field(repr=False)
    client_secret: str = dataclasses.field(repr=False)


type AzureCredentialSource = AzureApiKeyCredentialSource | AzureEntraCredentialSource


@dataclasses.dataclass(frozen=True)
class VertexCredentialSource:
    """Mounted ADC file reference; credential contents load during model construction."""

    credentials_file: Path


@dataclasses.dataclass(frozen=True)
class BedrockCredentialSource:
    """Resolved Bedrock credentials, hidden from configuration reprs."""

    access_key_id: str = dataclasses.field(default="", repr=False)
    secret_access_key: str = dataclasses.field(default="", repr=False)
    session_token: str | None = dataclasses.field(default=None, repr=False)
    role_arn: str | None = dataclasses.field(default=None, repr=False)


type CredentialSource = (
    AnthropicCredentialSource
    | AzureCredentialSource
    | VertexCredentialSource
    | BedrockCredentialSource
)


@dataclasses.dataclass(frozen=True)
class VertexProviderParameters:
    """Project and region settings shared by Vertex model families."""

    project: str | None
    region: str


@dataclasses.dataclass(frozen=True)
class BedrockProviderParameters:
    """Resolved Bedrock region."""

    region: str


@dataclasses.dataclass(frozen=True)
class AzureProviderParameters:
    """Resolved Azure API version; endpoint and deployment use the shared model fields."""

    api_version: str


type ProviderParameters = (
    VertexProviderParameters | BedrockProviderParameters | AzureProviderParameters
)


@dataclasses.dataclass(frozen=True)
class ModelParameters:
    """Resolved model settings and lazy credentials for one provider constructor."""

    model: str
    base_url: str | None = None
    provider: ProviderParameters | None = None
    credentials: CredentialSource | None = dataclasses.field(default=None, repr=False)
    api_key: str | None = dataclasses.field(default=None, repr=False)
    max_output_tokens: int | None = None


@dataclasses.dataclass(frozen=True)
class ResolvedModelFamily:
    """Resolved model family with hosting, connection, and readiness configuration."""

    name: Literal["anthropic", "google", "openai"]
    expected_envs: tuple[str, ...]
    credential_file_envs: tuple[str, ...] = ()
    hosting: Literal["anthropic", "vertex", "bedrock", "openai", "azure"] = dataclasses.field(
        kw_only=True
    )
    model: str | None = dataclasses.field(kw_only=True, default=None)
    base_url: str | None = None
    provider: ProviderParameters | None = None
    credentials: CredentialSource | None = dataclasses.field(default=None, repr=False)
    api_key: str | None = dataclasses.field(default=None, repr=False)


def _is_native_openai_endpoint(base_url: str | None) -> bool:
    """Native OpenAI uses HTTPS to the public API host or the SDK's default endpoint."""
    if not base_url:
        return True
    try:
        parsed_url = urlparse(base_url)
        hostname = (parsed_url.hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    if hostname != "api.openai.com":
        return False
    if parsed_url.scheme.lower() != "https":
        raise ValueError("Native OpenAI endpoint must use HTTPS")
    return True


def _parse_azure_api_version_date(api_version: str | None) -> tuple[int, int, int] | None:
    if not api_version:
        return None
    try:
        version_date = api_version.split("-preview", 1)[0]
        year, month, day = (int(part) for part in version_date.split("-"))
    except ValueError:
        return None
    return year, month, day


def azure_api_version_supports_structured_outputs(api_version: str | None) -> bool:
    """Return whether an Azure OpenAI API version supports structured outputs."""
    version = _parse_azure_api_version_date(api_version)
    return version is not None and version >= (2024, 8, 1)


def azure_api_version_supports_responses(api_version: str | None) -> bool:
    """Return whether an Azure OpenAI API version supports Responses API."""
    version = _parse_azure_api_version_date(api_version)
    return version is not None and version >= (2025, 3, 1)
