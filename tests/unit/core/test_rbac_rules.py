"""OLS-3465: shared RBAC rule normalization and pre-validation drop."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from lightspeed_agent_core.rbac_rules import drop_hedged_rbac_rules, rbac_rule_complete
from tests.helpers import make_model_route

VALID_RULE = {
    "apiGroups": ["apps"],
    "resources": ["deployments"],
    "verbs": ["patch"],
    "justification": "kubectl patch deployment/foo",
}


class TestRbacRuleComplete:
    def test_valid_rule(self) -> None:
        assert rbac_rule_complete(dict(VALID_RULE))

    def test_core_api_group_empty_string_is_valid(self) -> None:
        assert rbac_rule_complete(dict(VALID_RULE, apiGroups=[""]))

    def test_missing_or_empty_arrays(self) -> None:
        for field in ("apiGroups", "resources", "verbs"):
            rule = dict(VALID_RULE)
            del rule[field]
            assert not rbac_rule_complete(rule)
            rule = dict(VALID_RULE, **{field: []})
            assert not rbac_rule_complete(rule)

    def test_empty_string_items_in_resources_or_verbs(self) -> None:
        assert not rbac_rule_complete(dict(VALID_RULE, resources=[""]))
        assert not rbac_rule_complete(dict(VALID_RULE, verbs=["get", ""]))

    def test_empty_string_justification(self) -> None:
        assert not rbac_rule_complete(dict(VALID_RULE, justification=""))

    def test_missing_or_non_string_justification(self) -> None:
        rule = dict(VALID_RULE)
        del rule["justification"]
        assert not rbac_rule_complete(rule)
        assert not rbac_rule_complete(dict(VALID_RULE, justification=None))

    def test_non_dict_rule(self) -> None:
        assert not rbac_rule_complete("apps")
        assert not rbac_rule_complete(None)


class TestDropHedgedRbacRules:
    def _output(self) -> dict[str, Any]:
        hedged = {
            "apiGroups": ["route.openshift.io"],
            "resources": [],
            "verbs": [],
            "justification": "may be unnecessary",
        }
        return {
            "actionRequired": "True",
            "options": [
                {
                    "title": "t",
                    "rbac": {
                        "namespaceScoped": [dict(VALID_RULE, namespace="prod")],
                        "clusterScoped": [hedged, dict(VALID_RULE)],
                    },
                }
            ],
        }

    def test_drops_only_hedged_rules_in_place(self) -> None:
        output = self._output()
        drop_hedged_rbac_rules(output)
        assert output["options"][0]["rbac"]["namespaceScoped"] == [
            dict(VALID_RULE, namespace="prod")
        ]
        assert output["options"][0]["rbac"]["clusterScoped"] == [dict(VALID_RULE)]

    def test_removes_emptied_scope_lists_and_rbac(self) -> None:
        hedged = {
            "apiGroups": ["route.openshift.io"],
            "resources": [],
            "verbs": [],
            "justification": "may be unnecessary",
        }
        output = {
            "actionRequired": "True",
            "options": [
                # all rules hedged: scope lists and rbac must be removed
                {
                    "title": "a",
                    "rbac": {"namespaceScoped": [hedged], "clusterScoped": [dict(hedged)]},
                },
                # one side emptied, the other keeps a valid rule
                {
                    "title": "b",
                    "rbac": {"clusterScoped": [dict(VALID_RULE)], "namespaceScoped": [hedged]},
                },
                # rbac whose only scope list is already empty
                {"title": "c", "rbac": {"clusterScoped": []}},
                # rbac with only non-scope keys: left untouched
                {"title": "d", "rbac": {"note": "unrecognized shape"}},
            ],
        }
        drop_hedged_rbac_rules(output)
        assert "rbac" not in output["options"][0]
        opt_b = output["options"][1]["rbac"]
        assert opt_b == {"clusterScoped": [dict(VALID_RULE)]}
        # an already-empty scope list is likewise removed
        assert "rbac" not in output["options"][2]
        # unrecognized rbac keys are not this function's business
        assert output["options"][3]["rbac"] == {"note": "unrecognized shape"}

    def test_ignores_non_matching_shapes(self) -> None:
        for bad in (None, "text", [], {"options": "nope"}, {"options": [1, "x"]}):
            drop_hedged_rbac_rules(bad)  # must not raise


RAC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "actionRequired": {"type": "string", "enum": ["True", "False"]},
        "options": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "rbac": {
                        "type": "object",
                        "properties": {
                            "clusterScoped": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "apiGroups": {
                                            "type": "array",
                                            "items": {"type": "string"},
                                            "minItems": 1,
                                        },
                                        "resources": {
                                            "type": "array",
                                            "items": {"type": "string"},
                                            "minItems": 1,
                                        },
                                        "verbs": {
                                            "type": "array",
                                            "items": {"type": "string"},
                                            "minItems": 1,
                                        },
                                        "justification": {
                                            "type": "string",
                                            "minLength": 1,
                                        },
                                    },
                                    "required": [
                                        "apiGroups",
                                        "resources",
                                        "verbs",
                                        "justification",
                                    ],
                                },
                            }
                        },
                    },
                },
                "required": ["title"],
            },
        },
    },
    "required": ["actionRequired", "options"],
}


@pytest.mark.asyncio
async def test_fast_path_drops_hedged_rules_before_schema_validation() -> None:
    """A schema-valid agent JSON with a hedged rule must not fail validation.

    Mirrors the operator output schema's minItems/minLength (operator PR
    OLS-3465): without the pre-validation drop this fast path raises and the
    step falls through to shaping, where a repeated hedge loses the analysis.
    """
    from langchain_core.messages import AIMessage

    from lightspeed_agent_core.providers.deepagents import _shape_structured_output

    agent_text = json.dumps(
        {
            "actionRequired": "True",
            "options": [
                {
                    "title": "t",
                    "rbac": {
                        "clusterScoped": [
                            {
                                "apiGroups": ["route.openshift.io"],
                                "resources": [],
                                "verbs": [],
                                "justification": "may be unnecessary",
                            }
                        ]
                    },
                }
            ],
        }
    )
    bound = MagicMock()
    bound.ainvoke = AsyncMock(
        return_value={"parsed": {}, "raw": AIMessage(content="{}"), "parsing_error": None}
    )
    model = MagicMock()
    model.with_structured_output.return_value = bound
    create_model = Mock(return_value=model)

    result = await _shape_structured_output(
        make_model_route(create_model), RAC_SCHEMA, "sys", "ask", agent_text, Mock()
    )

    # Hedged rule dropped; emptied containers removed so schema validation passes.
    assert "rbac" not in result["options"][0]
    create_model.assert_not_called()


@pytest.mark.asyncio
async def test_shaped_output_drops_hedged_rules_before_schema_validation() -> None:
    """The shaping pass result goes through the same pre-validation drop."""
    from langchain_core.messages import AIMessage

    from lightspeed_agent_core.providers.deepagents import _shape_structured_output

    parsed = {
        "actionRequired": "True",
        "options": [
            {
                "title": "t",
                "rbac": {
                    "clusterScoped": [
                        {
                            "apiGroups": [""],
                            "resources": ["nodes", ""],
                            "verbs": ["get"],
                            "justification": "",
                        }
                    ]
                },
            }
        ],
    }
    bound = MagicMock()
    bound.ainvoke = AsyncMock(
        return_value={
            "parsed": parsed,
            "raw": AIMessage(content=json.dumps(parsed)),
            "parsing_error": None,
        }
    )
    model = MagicMock()
    model.with_structured_output.return_value = bound
    route = replace_route(model)

    result = await _shape_structured_output(route, RAC_SCHEMA, "sys", "ask", "report", Mock())

    assert "rbac" not in result["options"][0]


def replace_route(model: MagicMock) -> Any:
    from dataclasses import replace

    return replace(
        make_model_route(Mock(return_value=model)),
        structured_output_schema_mode="raw_json_schema",
        structured_output_method="json_schema",
    )
