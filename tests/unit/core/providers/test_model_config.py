"""Tests for resolved provider configuration types."""


def test_provider_parameter_types_are_defined_in_core() -> None:
    from lightspeed_agent_core.providers.model_config import (
        AnthropicCredentialSource,
        BedrockCredentialSource,
        BedrockProviderParameters,
        ModelParameters,
        VertexCredentialSource,
        VertexProviderParameters,
    )

    types = (
        AnthropicCredentialSource,
        BedrockCredentialSource,
        BedrockProviderParameters,
        ModelParameters,
        VertexCredentialSource,
        VertexProviderParameters,
    )
    assert all(
        provider_type.__module__ == "lightspeed_agent_core.providers.model_config"
        for provider_type in types
    )
