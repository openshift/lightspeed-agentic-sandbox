"""OLS-3465: RBAC predicate drift test against the operator's CRD schema.

The fixture in ``fixtures/analysisresult_rbac_schema.yaml`` is a vendored
copy of the ``rbac`` branch of the operator's ``AnalysisResult`` CRD.  The
tests below mechanically derive boundary cases from that schema — nothing
is hardcoded — so a change on either side (the operator CRD, or the
predicate / drop-loop limits in this repo) fails here instead of drifting
silently into an API-server rejection that loses the entire analysis at
runtime.

Documented, intentional deviations from raw schema validation are asserted
explicitly:

* strippable empties on optional fields (``namespace``/``resourceNames`` set
  to ``""``, ``[]``, or ``{}``) are treated as omitted —
  ``_strip_empty_values`` deletes them before the patch;
* over-length ``justification`` stays valid at the predicate level because
  ``status.py`` truncates prose instead of dropping the rule.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from lightspeed_agentic.publish_results.rbac_rules import rbac_rule_violation
from lightspeed_agentic.publish_results.status import _MAX_RBAC_SCOPE_RULES

FIXTURE = Path(__file__).parent / "fixtures" / "analysisresult_rbac_schema.yaml"

BASE_RULE = {
    "apiGroups": ["apps"],
    "resources": ["deployments"],
    "verbs": ["patch"],
    "justification": "kubectl patch deployment/foo",
}


def _rbac_schema() -> dict:
    return yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))["rbac"]


def _rule_schema() -> dict:
    return _rbac_schema()["properties"]["namespaceScoped"]["items"]


def _rule(**overrides: object) -> dict:
    rule = dict(BASE_RULE)
    rule.update(overrides)
    return rule


class TestPredicateTracksCrdSchema:
    def test_predicate_covers_exactly_the_schema_fields(self) -> None:
        """A new CRD rule field must be consciously added to the predicate;
        a removed one consciously dropped. Fail loudly instead of letting an
        unconstrained field reject the patch at runtime."""
        assert set(_rule_schema()["properties"]) == {
            "apiGroups",
            "justification",
            "namespace",
            "resourceNames",
            "resources",
            "verbs",
        }

    def test_required_fields_derived_from_schema(self) -> None:
        for field in _rule_schema()["required"]:
            rule = dict(BASE_RULE)
            del rule[field]
            assert rbac_rule_violation(rule) is not None, field
        # Optional fields are absent from BASE_RULE; every other test
        # passing proves absence stays valid.

    def test_scope_item_schemas_are_identical(self) -> None:
        """The operator defines the two scope item schemas separately; the
        predicate applies one rule schema to both, so any divergence between
        them would silently under- or over-validate clusterScoped rules."""
        props = _rbac_schema()["properties"]
        assert props["namespaceScoped"]["items"] == props["clusterScoped"]["items"]

    def test_scope_limits_match_drop_loop_constant(self) -> None:
        for scope in ("namespaceScoped", "clusterScoped"):
            spec = _rbac_schema()["properties"][scope]
            assert spec["minItems"] == 1  # empty lists stripped before publish
            assert spec["maxItems"] == _MAX_RBAC_SCOPE_RULES
        assert _rbac_schema()["minProperties"] == 1  # empty rbac stripped

    def test_array_field_boundaries_derived_from_schema(self) -> None:
        rule_schema = _rule_schema()
        required = set(rule_schema["required"])
        for field in ("apiGroups", "resources", "verbs", "resourceNames"):
            spec = rule_schema["properties"][field]
            item = spec["items"]
            longest = "a" * item["maxLength"]
            # Boundary list sizes.
            assert rbac_rule_violation(_rule(**{field: [longest] * spec["minItems"]})) is None
            assert rbac_rule_violation(_rule(**{field: [longest] * spec["maxItems"]})) is None
            assert (
                rbac_rule_violation(_rule(**{field: [longest] * (spec["maxItems"] + 1)}))
                is not None
            )
            # Item length boundaries.
            assert rbac_rule_violation(_rule(**{field: [longest]})) is None
            assert (
                rbac_rule_violation(_rule(**{field: ["a" * (item["maxLength"] + 1)]})) is not None
            )
            # Empty-string items: valid only where the schema imposes no
            # item minLength (apiGroups keeps "" for the core API group).
            if item.get("minLength") == 1:
                assert rbac_rule_violation(_rule(**{field: [""]})) is not None
            else:
                assert "minLength" not in item, field
                assert rbac_rule_violation(_rule(**{field: [""]})) is None
            # Non-string items and non-list containers always fail.
            assert rbac_rule_violation(_rule(**{field: [123]})) is not None
            assert rbac_rule_violation(_rule(**{field: "apps"})) is not None
            # Empty list: rejected when required, treated as omitted
            # (stripped before the patch) when optional.
            if field in required:
                assert rbac_rule_violation(_rule(**{field: []})) is not None
            else:
                assert rbac_rule_violation(_rule(**{field: []})) is None

    def test_namespace_derived_from_schema(self) -> None:
        props = _rule_schema()["properties"]["namespace"]
        assert rbac_rule_violation(_rule(namespace="a" * props["maxLength"])) is None
        assert rbac_rule_violation(_rule(namespace="a" * (props["maxLength"] + 1))) is not None
        assert rbac_rule_violation(_rule(namespace=123)) is not None
        assert rbac_rule_violation(_rule(namespace=None)) is not None
        # Intentional deviation: strippable empties are treated as omitted.
        for empty in ("", [], {}):
            assert rbac_rule_violation(_rule(namespace=empty)) is None

    def test_namespace_pattern_cross_checked_with_crd_cel(self) -> None:
        """Extract the DNS-label regex from the CRD's CEL rule and verify
        the predicate agrees with it on a probe set."""
        cel = _rule_schema()["properties"]["namespace"]["x-kubernetes-validations"][0]["rule"]
        match = re.fullmatch(r"self\.matches\('(.+)'\)", cel)
        assert match is not None, f"unrecognized CEL rule: {cel}"
        pattern = match.group(1)
        for probe in ("prod", "prod-1", "p", "0prod", "Prod", "-prod", "prod_1", "prod-"):
            expected_valid = re.fullmatch(pattern, probe) is not None
            got = rbac_rule_violation(_rule(namespace=probe))
            assert (got is None) == expected_valid, probe

    def test_justification_derived_from_schema(self) -> None:
        props = _rule_schema()["properties"]["justification"]
        assert rbac_rule_violation(_rule(justification="x")) is None
        assert rbac_rule_violation(_rule(justification="")) is not None
        assert rbac_rule_violation(_rule(justification=None)) is not None
        assert rbac_rule_violation(_rule(justification="x" * props["maxLength"])) is None
        # Intentional deviation: status.py truncates prose instead of
        # dropping the rule, so over-length justification stays valid here.
        assert rbac_rule_violation(_rule(justification="x" * (props["maxLength"] + 1))) is None

    def test_unknown_rule_keys_stay_valid(self) -> None:
        """The CRD does not restrict additional rule properties; unknown
        keys are pruned by the API server, not rejected."""
        assert rbac_rule_violation(_rule(unknownKey="value")) is None
