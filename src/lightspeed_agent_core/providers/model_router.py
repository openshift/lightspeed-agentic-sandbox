"""Resolve model construction for supported DeepAgents routes.

Routing happens at startup, without importing provider SDKs or creating clients.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import urlparse

from lightspeed_agent_core.providers.model_config import (
    ModelParameters,
    ResolvedModelFamily,
    _is_native_openai_endpoint,
)

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel, LanguageModelInput
    from langchain_core.runnables import Runnable

    from lightspeed_agent_core.inspection.inspector import ClassifierClient
    from lightspeed_agent_core.providers.model_config import AzureProviderParameters


ModelCreator = Callable[[ModelParameters, dict[str, Any] | None], "BaseChatModel"]


def _uses_native_openai_endpoint(model_family: ResolvedModelFamily) -> bool:
    """Select the native OpenAI route only for its public API endpoint."""
    return model_family.hosting == "openai" and _is_native_openai_endpoint(model_family.base_url)


@dataclass(frozen=True)
class ResolvedModelRoute:
    """Resolved hosting identity, lazy model factory, and output-shaping policy.

    Provider-specific schema hooks let execution shape results without branching
    on SDK or endpoint type.
    """

    route: str
    model: str
    create_model: ModelCreator
    model_parameters: ModelParameters = field(repr=False)
    telemetry_provider: str
    structured_output_method: Literal["function_calling", "json_schema"]
    structured_output_schema_mode: Literal["pydantic", "raw_json_schema"] = "pydantic"
    translate_output_schema: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    bind_structured_output: (
        Callable[[BaseChatModel, dict[str, Any]], Runnable[LanguageModelInput, dict[str, Any]]]
        | None
    ) = None
    create_classifier_client: Callable[[BaseChatModel], ClassifierClient] | None = None


def resolve_model_route(
    model: str | None = None,
    *,
    model_family: ResolvedModelFamily,
) -> ResolvedModelRoute:
    """Return a typed route for a supported model family and hosting backend.

    Route model precedence is an explicit override, then the resolved family model.
    Every model family must resolve a model; model clients remain unconstructed and
    readiness is checked by the caller.
    """
    effective_model = model or model_family.model
    if not effective_model:
        raise ValueError(f"No model configured for {model_family.name}")
    match model_family.name:
        case "openai":
            match model_family.hosting:
                case "azure":
                    from lightspeed_agent_core.providers.models.openai import (
                        azure_structured_output_schema,
                        bind_azure_output,
                        create_azure_classifier_client,
                        create_azure_model,
                    )

                    provider = cast("AzureProviderParameters", model_family.provider)
                    return ResolvedModelRoute(
                        route="azure",
                        model=effective_model,
                        create_model=create_azure_model,
                        model_parameters=ModelParameters(
                            model=effective_model,
                            base_url=model_family.base_url,
                            provider=model_family.provider,
                            credentials=model_family.credentials,
                        ),
                        telemetry_provider="openai",
                        structured_output_method="json_schema",
                        structured_output_schema_mode="raw_json_schema",
                        translate_output_schema=lambda schema: azure_structured_output_schema(
                            schema, api_version=provider.api_version
                        ),
                        bind_structured_output=bind_azure_output,
                        create_classifier_client=create_azure_classifier_client,
                    )
                case _:
                    from lightspeed_agent_core.providers.models.openai import (
                        bind_openai_compatible_output,
                        create_native_openai_model,
                        create_openai_compatible_classifier_client,
                        create_openai_compatible_model,
                        native_openai_structured_output_schema,
                        openai_compatible_structured_output_schema,
                    )

                    is_native = _uses_native_openai_endpoint(model_family)
                    return ResolvedModelRoute(
                        route="openai" if is_native else "openai-compatible",
                        model=effective_model,
                        create_model=(
                            create_native_openai_model
                            if is_native
                            else create_openai_compatible_model
                        ),
                        model_parameters=ModelParameters(
                            model=effective_model,
                            base_url=model_family.base_url,
                            api_key=model_family.api_key,
                        ),
                        telemetry_provider="openai",
                        structured_output_method="json_schema",
                        structured_output_schema_mode="raw_json_schema",
                        translate_output_schema=(
                            native_openai_structured_output_schema
                            if is_native
                            else openai_compatible_structured_output_schema
                        ),
                        bind_structured_output=None if is_native else bind_openai_compatible_output,
                        create_classifier_client=(
                            None if is_native else create_openai_compatible_classifier_client
                        ),
                    )
        case "google":
            from lightspeed_agent_core.providers.models.gemini import create_vertex_gemini_model

            return ResolvedModelRoute(
                route="vertex/google",
                model=effective_model,
                create_model=create_vertex_gemini_model,
                model_parameters=ModelParameters(
                    model=effective_model,
                    base_url=model_family.base_url,
                    provider=model_family.provider,
                    credentials=model_family.credentials,
                ),
                telemetry_provider="gcp.vertex_ai",
                structured_output_method="json_schema",
                structured_output_schema_mode="raw_json_schema",
            )
        case "anthropic":
            from lightspeed_agent_core.providers.models.anthropic import (
                anthropic_tool_schema,
                bind_anthropic_output,
                create_bedrock_model,
                create_direct_model,
                create_vertex_model,
            )

            # The family snapshots model and host settings; explicit route overrides win.
            base_url = model_family.base_url
            match model_family.hosting:
                case "vertex":
                    return ResolvedModelRoute(
                        route="vertex/anthropic",
                        model=effective_model,
                        create_model=create_vertex_model,
                        model_parameters=ModelParameters(
                            model=effective_model,
                            base_url=base_url,
                            provider=model_family.provider,
                            credentials=model_family.credentials,
                        ),
                        telemetry_provider="gcp.vertex_ai",
                        structured_output_method="json_schema",
                        translate_output_schema=anthropic_tool_schema,
                        bind_structured_output=bind_anthropic_output,
                    )
                case "bedrock" if effective_model.startswith("openai."):
                    from lightspeed_agent_core.providers.models.openai import (
                        create_mantle_openai_model,
                        native_openai_structured_output_schema,
                    )

                    return ResolvedModelRoute(
                        route="bedrock/mantle",
                        model=effective_model,
                        create_model=create_mantle_openai_model,
                        model_parameters=ModelParameters(
                            model=effective_model,
                            base_url=base_url,
                            provider=model_family.provider,
                            credentials=model_family.credentials,
                        ),
                        telemetry_provider="aws.bedrock",
                        structured_output_method="json_schema",
                        structured_output_schema_mode="raw_json_schema",
                        translate_output_schema=native_openai_structured_output_schema,
                    )
                case "bedrock":
                    return ResolvedModelRoute(
                        route="bedrock/anthropic",
                        model=effective_model,
                        create_model=create_bedrock_model,
                        model_parameters=ModelParameters(
                            model=effective_model,
                            base_url=base_url,
                            provider=model_family.provider,
                            credentials=model_family.credentials,
                        ),
                        telemetry_provider="aws.bedrock",
                        structured_output_method="function_calling",
                        translate_output_schema=anthropic_tool_schema,
                        bind_structured_output=bind_anthropic_output,
                    )
                case _:
                    # Configuration guarantees the remaining hosting is direct Anthropic.
                    method: Literal["function_calling", "json_schema"] = "function_calling"
                    if (
                        base_url
                        and (urlparse(base_url).hostname or "").lower().rstrip(".")
                        != "api.anthropic.com"
                    ):
                        method = "json_schema"
                    return ResolvedModelRoute(
                        route="anthropic",
                        model=effective_model,
                        create_model=create_direct_model,
                        model_parameters=ModelParameters(
                            model=effective_model,
                            base_url=base_url,
                            credentials=model_family.credentials,
                        ),
                        telemetry_provider="anthropic",
                        structured_output_method=method,
                        translate_output_schema=anthropic_tool_schema,
                        bind_structured_output=bind_anthropic_output,
                    )
