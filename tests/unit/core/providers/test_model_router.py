"""Offline contracts for incremental model routing to DeepAgents."""

from __future__ import annotations

from lightspeed_agent_core.providers.models import anthropic


def test_model_route_has_typed_construction_inputs_without_legacy_sdk() -> None:
    from lightspeed_agent_core.providers.model_config import VertexProviderParameters
    from lightspeed_agent_core.providers.model_router import ModelParameters, ResolvedModelRoute

    route = ResolvedModelRoute(
        route="vertex/anthropic",
        model="test-model",
        create_model=anthropic.create_vertex_model,
        model_parameters=ModelParameters(
            model="test-model",
            provider=VertexProviderParameters(project="test-project", region="us-east5"),
        ),
        telemetry_provider="gcp.vertex_ai",
        structured_output_method="json_schema",
    )

    assert route.route == "vertex/anthropic"
    assert route.telemetry_provider == "gcp.vertex_ai"
    assert route.model_parameters.provider.project == "test-project"
