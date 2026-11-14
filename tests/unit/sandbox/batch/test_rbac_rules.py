"""OLS-3465: RBAC rule predicate used by AnalysisResult publish normalization."""

from __future__ import annotations

from lightspeed_agentic.publish_results.rbac_rules import rbac_rule_violation

VALID_RULE = {
    "apiGroups": ["apps"],
    "resources": ["deployments"],
    "verbs": ["patch"],
    "justification": "kubectl patch deployment/foo",
}


class TestRbacRuleViolation:
    def test_valid_rule(self) -> None:
        assert rbac_rule_violation(dict(VALID_RULE)) is None

    def test_core_api_group_empty_string_is_valid(self) -> None:
        assert rbac_rule_violation(dict(VALID_RULE, apiGroups=[""])) is None

    def test_missing_or_empty_arrays(self) -> None:
        for field in ("apiGroups", "resources", "verbs"):
            rule = dict(VALID_RULE)
            del rule[field]
            assert rbac_rule_violation(rule) == f"{field} is missing or empty"
            rule = dict(VALID_RULE, **{field: []})
            assert rbac_rule_violation(rule) == f"{field} is missing or empty"

    def test_non_string_api_groups_item(self) -> None:
        assert (
            rbac_rule_violation(dict(VALID_RULE, apiGroups=[123]))
            == "apiGroups contains a non-string item"
        )
        assert (
            rbac_rule_violation(dict(VALID_RULE, apiGroups=["apps", None]))
            == "apiGroups contains a non-string item"
        )

    def test_over_length_list_items(self) -> None:
        assert (
            rbac_rule_violation(dict(VALID_RULE, apiGroups=["x" * 254]))
            == "apiGroups contains an item longer than 253 characters"
        )
        assert (
            rbac_rule_violation(dict(VALID_RULE, resources=["x" * 254]))
            == "resources contains an item longer than 253 characters"
        )
        assert (
            rbac_rule_violation(dict(VALID_RULE, verbs=["x" * 64]))
            == "verbs contains an item longer than 63 characters"
        )
        # Boundary lengths stay valid.
        assert rbac_rule_violation(dict(VALID_RULE, apiGroups=["x" * 253])) is None
        assert rbac_rule_violation(dict(VALID_RULE, resources=["x" * 253])) is None
        assert rbac_rule_violation(dict(VALID_RULE, verbs=["x" * 63])) is None

    def test_resource_names(self) -> None:
        # Missing or strippable-empty resourceNames never reach the CRD
        # (_strip_empty_values deletes them), so they stay valid.
        assert rbac_rule_violation(dict(VALID_RULE, resourceNames=["pod-a"])) is None
        for empty in ("", [], {}):
            assert rbac_rule_violation(dict(VALID_RULE, resourceNames=empty)) is None
        for bad in (None, 123, "pod-a", [""], [123], ["x" * 254], [f"n{i}" for i in range(51)]):
            assert rbac_rule_violation(dict(VALID_RULE, resourceNames=bad)) == (
                "resourceNames is invalid "
                "(must hold at most 50 non-empty strings of at most 253 characters)"
            )

    def test_namespace(self) -> None:
        assert rbac_rule_violation(dict(VALID_RULE, namespace="prod-1")) is None
        # Strippable-empty namespaces never reach the CRD (deleted by
        # _strip_empty_values), so they stay valid.
        for empty in ("", [], {}):
            assert rbac_rule_violation(dict(VALID_RULE, namespace=empty)) is None
        assert rbac_rule_violation(dict(VALID_RULE, namespace=123)) == "namespace is not a string"
        assert rbac_rule_violation(dict(VALID_RULE, namespace=None)) == "namespace is not a string"
        for bad in ("Prod", "-prod", "prod_1", "x" * 64):
            assert rbac_rule_violation(dict(VALID_RULE, namespace=bad)) == (
                "namespace is not a valid DNS label "
                "(max 63 characters, lowercase alphanumeric and hyphens)"
            )

    def test_oversized_lists(self) -> None:
        assert (
            rbac_rule_violation(dict(VALID_RULE, apiGroups=[f"g{i}" for i in range(21)]))
            == "apiGroups exceeds the CRD limit of 20 items"
        )
        assert (
            rbac_rule_violation(dict(VALID_RULE, resources=[f"r{i}" for i in range(21)]))
            == "resources exceeds the CRD limit of 20 items"
        )
        assert (
            rbac_rule_violation(dict(VALID_RULE, verbs=[f"v{i}" for i in range(11)]))
            == "verbs exceeds the CRD limit of 10 items"
        )
        assert rbac_rule_violation(
            dict(VALID_RULE, resourceNames=[f"n{i}" for i in range(51)])
        ) == (
            "resourceNames is invalid "
            "(must hold at most 50 non-empty strings of at most 253 characters)"
        )
        # Boundary sizes stay valid.
        assert rbac_rule_violation(dict(VALID_RULE, apiGroups=["apps"] * 20)) is None
        assert rbac_rule_violation(dict(VALID_RULE, resources=["pods"] * 20)) is None
        assert rbac_rule_violation(dict(VALID_RULE, verbs=["get"] * 10)) is None
        assert rbac_rule_violation(dict(VALID_RULE, resourceNames=["n"] * 50)) is None

    def test_empty_string_items_in_resources_or_verbs(self) -> None:
        assert (
            rbac_rule_violation(dict(VALID_RULE, resources=[""]))
            == "resources contains an empty or non-string item"
        )
        assert (
            rbac_rule_violation(dict(VALID_RULE, verbs=["get", ""]))
            == "verbs contains an empty or non-string item"
        )

    def test_empty_string_justification(self) -> None:
        assert (
            rbac_rule_violation(dict(VALID_RULE, justification=""))
            == "justification is missing or empty"
        )

    def test_missing_or_non_string_justification(self) -> None:
        rule = dict(VALID_RULE)
        del rule["justification"]
        assert rbac_rule_violation(rule) == "justification is missing or empty"
        assert (
            rbac_rule_violation(dict(VALID_RULE, justification=None))
            == "justification is missing or empty"
        )

    def test_non_dict_rule(self) -> None:
        assert rbac_rule_violation("apps") == "rule is not a JSON object"
        assert rbac_rule_violation(None) == "rule is not a JSON object"
