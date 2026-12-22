"""Resolve generic provider settings and credential references for startup.

The operator sets LIGHTSPEED_* values on the sandbox pod. All implemented routes
keep these values in typed configuration rather than mutating process-global
SDK settings during configuration resolution.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from lightspeed_agent_core.providers.model_config import (
    AnthropicCredentialSource as AnthropicCredentialSource,
)
from lightspeed_agent_core.providers.model_config import (
    AzureApiKeyCredentialSource as AzureApiKeyCredentialSource,
)
from lightspeed_agent_core.providers.model_config import (
    AzureCredentialSource as AzureCredentialSource,
)
from lightspeed_agent_core.providers.model_config import (
    AzureEntraCredentialSource as AzureEntraCredentialSource,
)
from lightspeed_agent_core.providers.model_config import (
    AzureProviderParameters as AzureProviderParameters,
)
from lightspeed_agent_core.providers.model_config import (
    BedrockCredentialSource as BedrockCredentialSource,
)
from lightspeed_agent_core.providers.model_config import (
    BedrockProviderParameters as BedrockProviderParameters,
)
from lightspeed_agent_core.providers.model_config import (
    CredentialSource as CredentialSource,
)
from lightspeed_agent_core.providers.model_config import (
    ModelParameters as ModelParameters,
)
from lightspeed_agent_core.providers.model_config import (
    ProviderParameters as ProviderParameters,
)
from lightspeed_agent_core.providers.model_config import (
    ResolvedModelFamily as ResolvedModelFamily,
)
from lightspeed_agent_core.providers.model_config import (
    VertexCredentialSource as VertexCredentialSource,
)
from lightspeed_agent_core.providers.model_config import (
    VertexProviderParameters as VertexProviderParameters,
)
from lightspeed_agent_core.providers.model_config import (
    _is_native_openai_endpoint,
)
from lightspeed_agent_core.providers.model_config import (
    azure_api_version_supports_responses as azure_api_version_supports_responses,
)
from lightspeed_agent_core.providers.model_config import (
    azure_api_version_supports_structured_outputs as azure_api_version_supports_structured_outputs,
)

logger = logging.getLogger("lightspeed_agentic.config")

LLM_CREDENTIALS_PATH = "/var/run/secrets/llm-credentials"
DEFAULT_AZURE_API_VERSION = "2024-08-01-preview"
DEFAULT_VERTEX_REGION = "global"


def _llm_credentials_path() -> str:
    """Operator mount path; override for local e2e host mode when /var/run is not writable."""
    override = os.environ.get("LIGHTSPEED_LLM_CREDENTIALS_PATH", "").strip()
    return override or LLM_CREDENTIALS_PATH


def _resolved_value(value: str | None, env_name: str) -> str | None:
    """Return the explicit value or the corresponding legacy SDK environment value."""
    return value or os.environ.get(env_name, "").strip() or None


def _resolve_vertex_region(region: str | None) -> str:
    """Resolve the canonical Vertex region, defaulting to the global endpoint."""
    return region or DEFAULT_VERTEX_REGION


def _resolve_anthropic(model: str | None, url: str | None) -> ResolvedModelFamily:
    return ResolvedModelFamily(
        "anthropic",
        ("ANTHROPIC_API_KEY",),
        hosting="anthropic",
        model=model,
        base_url=url,
        credentials=AnthropicCredentialSource(
            api_key=os.environ.get("ANTHROPIC_API_KEY", "").strip(),
            auth_token=os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip() or None,
        ),
    )


def _resolve_vertex(
    model_provider: str | None,
    model: str | None,
    url: str | None,
    project: str | None,
    region: str | None,
) -> ResolvedModelFamily:
    if not model_provider:
        raise ValueError("LIGHTSPEED_MODEL_PROVIDER is required when LIGHTSPEED_PROVIDER=vertex")

    match model_provider:
        case "anthropic":
            resolved_region = _resolve_vertex_region(region)
            return ResolvedModelFamily(
                "anthropic",
                (),
                hosting="vertex",
                model=model,
                base_url=url,
                provider=VertexProviderParameters(project=project, region=resolved_region),
                credentials=VertexCredentialSource(
                    credentials_file=Path(_llm_credentials_path())
                    / "GOOGLE_APPLICATION_CREDENTIALS"
                ),
            )
        case "google":
            resolved_region = _resolve_vertex_region(region)
            return ResolvedModelFamily(
                "google",
                (),
                hosting="vertex",
                model=model,
                base_url=url,
                provider=VertexProviderParameters(project=project, region=resolved_region),
                credentials=VertexCredentialSource(
                    credentials_file=Path(_llm_credentials_path())
                    / "GOOGLE_APPLICATION_CREDENTIALS"
                ),
            )
        case _:
            raise ValueError(
                f"Unknown LIGHTSPEED_MODEL_PROVIDER: {model_provider!r}. "
                "Supported: anthropic, google"
            )


def _resolve_openai(model: str | None, url: str | None) -> ResolvedModelFamily:
    base_url = url or os.environ.get("OPENAI_BASE_URL", "").strip() or None
    api_key = os.environ.get("OPENAI_API_KEY", "").strip() or None
    if _is_native_openai_endpoint(base_url):
        return ResolvedModelFamily(
            "openai",
            ("OPENAI_API_KEY",),
            hosting="openai",
            model=model,
            base_url=base_url,
            api_key=api_key,
        )

    return ResolvedModelFamily(
        "openai",
        ("OPENAI_API_KEY",),
        hosting="openai",
        model=_resolved_value(model, "OPENAI_MODEL"),
        base_url=base_url,
        api_key=api_key,
    )


def _read_credential_file(path: str) -> str | None:
    """Read a single credential file, return stripped content or None."""
    try:
        p = Path(path)
        if not p.is_file():
            return None
        content = p.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    return content or None


def _resolve_azure(
    model: str | None,
    url: str | None,
    api_version: str | None,
) -> ResolvedModelFamily:
    resolved_model = _resolved_value(model, "OPENAI_MODEL")
    resolved_base_url = url or os.environ.get("AZURE_OPENAI_ENDPOINT", "").strip() or None
    resolved_api_version = api_version or DEFAULT_AZURE_API_VERSION
    provider = AzureProviderParameters(api_version=resolved_api_version)

    creds_path = _llm_credentials_path()
    client_id = _read_credential_file(f"{creds_path}/client_id")
    tenant_id = _read_credential_file(f"{creds_path}/tenant_id")
    client_secret = _read_credential_file(f"{creds_path}/client_secret")

    if client_id and tenant_id and client_secret:
        # Entra ID mode — do NOT set AZURE_OPENAI_API_KEY
        logger.info("Azure credential resolution: Entra ID (service principal)")
        return ResolvedModelFamily(
            "openai",
            (),  # no env-based credentials needed
            hosting="azure",
            model=resolved_model,
            base_url=resolved_base_url,
            provider=provider,
            credentials=AzureEntraCredentialSource(
                tenant_id=tenant_id,
                client_id=client_id,
                client_secret=client_secret,
            ),
        )

    # API-key mode — check file first, then env
    api_key_file = _read_credential_file(f"{creds_path}/apitoken")
    if api_key_file:
        logger.info("Azure credential resolution: API key (from file)")
        return ResolvedModelFamily(
            "openai",
            (),
            provider=provider,
            credentials=AzureApiKeyCredentialSource(api_key=api_key_file),
            hosting="azure",
            model=resolved_model,
            base_url=resolved_base_url,
        )

    api_key_env = os.environ.get("AZURE_OPENAI_API_KEY", "").strip()
    if api_key_env:
        logger.info("Azure credential resolution: API key (from env)")
        return ResolvedModelFamily(
            "openai",
            (),
            provider=provider,
            credentials=AzureApiKeyCredentialSource(api_key=api_key_env),
            hosting="azure",
            model=resolved_model,
            base_url=resolved_base_url,
        )

    raise ValueError(
        "Azure OpenAI credentials not found. Provide either "
        "all three Entra ID files (client_id, tenant_id, client_secret) "
        f"at {creds_path}/, or an API key via apitoken file or "
        "AZURE_OPENAI_API_KEY env var."
    )


def _resolve_bedrock_credential(env_name: str, file_name: str) -> str | None:
    """Resolve one Bedrock credential from its environment or mounted file."""
    value = os.environ.get(env_name, "").strip()
    if value:
        return value
    return _read_credential_file(str(Path(_llm_credentials_path()) / file_name))


def _resolve_bedrock(
    model: str | None,
    url: str | None,
    region: str | None,
) -> ResolvedModelFamily:
    return ResolvedModelFamily(
        "anthropic",
        (),
        hosting="bedrock",
        model=model,
        base_url=url,
        provider=BedrockProviderParameters(
            region=region or os.environ.get("AWS_REGION", "").strip() or "us-east-1"
        ),
        credentials=BedrockCredentialSource(
            access_key_id=_resolve_bedrock_credential("AWS_ACCESS_KEY_ID", "aws_access_key_id")
            or "",
            secret_access_key=_resolve_bedrock_credential(
                "AWS_SECRET_ACCESS_KEY", "aws_secret_access_key"
            )
            or "",
            session_token=_resolve_bedrock_credential("AWS_SESSION_TOKEN", "aws_session_token"),
            role_arn=_resolve_bedrock_credential("role_arn", "role_arn"),
        ),
    )


def resolve_model_family() -> ResolvedModelFamily:
    """Read LIGHTSPEED_* vars and resolve typed provider and credential settings."""
    provider = os.environ.get("LIGHTSPEED_PROVIDER", "").strip().lower() or "anthropic"
    model = os.environ.get("LIGHTSPEED_MODEL", "").strip() or None
    model_provider = os.environ.get("LIGHTSPEED_MODEL_PROVIDER", "").strip().lower() or None
    url = os.environ.get("LIGHTSPEED_PROVIDER_URL", "").strip() or None
    project = os.environ.get("LIGHTSPEED_PROVIDER_PROJECT", "").strip() or None
    region = os.environ.get("LIGHTSPEED_PROVIDER_REGION", "").strip() or None
    api_version = os.environ.get("LIGHTSPEED_PROVIDER_API_VERSION", "").strip() or None

    match provider:
        case "anthropic":
            model_family = _resolve_anthropic(model, url)
        case "vertex":
            model_family = _resolve_vertex(model_provider, model, url, project, region)
        case "openai":
            model_family = _resolve_openai(model, url)
        case "azure":
            model_family = _resolve_azure(model, url, api_version)
        case "bedrock":
            model_family = _resolve_bedrock(model, url, region)
        case _:
            raise ValueError(
                f"Unknown provider: {provider!r}. "
                "Supported: anthropic, vertex, openai, azure, bedrock"
            )

    logger.info("Resolved LIGHTSPEED_PROVIDER=%s → model family=%s", provider, model_family.name)
    return model_family


def parse_tool_output_inspection_enabled() -> bool:
    """Parse the DeepAgents tool-result inspection toggle.

    Inspection is enabled by default. Non-empty values must be an explicit
    case-insensitive Boolean value.
    """
    raw = os.environ.get("LIGHTSPEED_TOOL_OUTPUT_INSPECTION_ENABLED", "").strip()
    if not raw:
        return True
    if raw.lower() == "true":
        return True
    if raw.lower() == "false":
        return False
    raise ValueError("LIGHTSPEED_TOOL_OUTPUT_INSPECTION_ENABLED must be true or false")


def parse_tool_output_redaction_enabled() -> bool:
    """Parse the DeepAgents tool-result redaction toggle; default to enabled."""
    raw = os.environ.get("LIGHTSPEED_TOOL_OUTPUT_REDACTION_ENABLED", "").strip()
    if not raw or raw.lower() == "true":
        return True
    if raw.lower() == "false":
        logger.warning(
            "Tool-output redaction is disabled; raw tool results may contain sensitive data"
        )
        return False
    raise ValueError("LIGHTSPEED_TOOL_OUTPUT_REDACTION_ENABLED must be true or false")


def parse_reasoning_config() -> dict[str, Any] | None:
    """Parse LIGHTSPEED_REASONING_CONFIG env var at startup.

    Returns None when absent/empty. Raises ValueError on malformed JSON
    or non-object types (per configuration.md rule 9a).
    """
    raw = os.environ.get("LIGHTSPEED_REASONING_CONFIG", "").strip()
    if not raw:
        return None

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"LIGHTSPEED_REASONING_CONFIG contains invalid JSON: {e}") from e

    if not isinstance(parsed, dict):
        raise ValueError(
            f"LIGHTSPEED_REASONING_CONFIG must be a JSON object, got {type(parsed).__name__}"
        )

    return parsed


def _parse_optional_positive_int(name: str) -> int | None:
    """Parse an optional positive-integer env var; None when absent or empty."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None

    try:
        value = int(raw)
    except ValueError as e:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}") from e

    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")

    return value


def parse_context_window() -> int | None:
    """Parse the optional LIGHTSPEED_CONTEXT_WINDOW env var at startup.

    Returns None when absent or empty so the model profile or SDK fallback
    applies. Raises ValueError on a value that is not a positive integer.
    """
    return _parse_optional_positive_int("LIGHTSPEED_CONTEXT_WINDOW")


def parse_max_output_tokens() -> int | None:
    """Parse the optional LIGHTSPEED_MAX_OUTPUT_TOKENS env var at startup.

    Returns None when absent or empty so the SDK default applies. Raises
    ValueError on a value that is not a positive integer.
    """
    return _parse_optional_positive_int("LIGHTSPEED_MAX_OUTPUT_TOKENS")


def parse_agent_timeout() -> int:
    """Parse LIGHTSPEED_AGENT_TIMEOUT_SECONDS env var at startup.

    Returns the timeout in seconds (int). Requires positive integer.
    Raises ValueError on missing, zero, negative, or malformed input.
    """
    raw = os.environ.get("LIGHTSPEED_AGENT_TIMEOUT_SECONDS", "").strip()
    if not raw:
        raise ValueError("LIGHTSPEED_AGENT_TIMEOUT_SECONDS is required but not set")

    try:
        timeout_seconds = int(raw)
    except ValueError as e:
        raise ValueError(
            f"LIGHTSPEED_AGENT_TIMEOUT_SECONDS must be a positive integer, got {raw!r}"
        ) from e

    if timeout_seconds <= 0:
        raise ValueError(
            f"LIGHTSPEED_AGENT_TIMEOUT_SECONDS must be positive, got {timeout_seconds}"
        )

    return timeout_seconds


def parse_max_turns() -> int:
    """Parse LIGHTSPEED_AGENT_MAX_TURNS env var at startup.

    Returns the max turns count (int). Requires integer between 1 and 500 inclusive.
    Raises ValueError on missing, out-of-range, or malformed input.
    """
    raw = os.environ.get("LIGHTSPEED_AGENT_MAX_TURNS", "").strip()
    if not raw:
        raise ValueError("LIGHTSPEED_AGENT_MAX_TURNS is required but not set")

    try:
        max_turns = int(raw)
    except ValueError as e:
        raise ValueError(f"LIGHTSPEED_AGENT_MAX_TURNS must be an integer, got {raw!r}") from e

    if max_turns < 1 or max_turns > 500:
        raise ValueError(f"LIGHTSPEED_AGENT_MAX_TURNS must be between 1 and 500, got {max_turns}")

    return max_turns
