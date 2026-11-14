"""Shared RBAC rule normalization (OLS-3465).

The operator's ``AnalysisResult`` CRD requires every RBAC rule to carry
non-empty ``apiGroups``/``resources``/``verbs`` (``minItems: 1`` with item
``minLength: 1`` on resources/verbs) and a non-empty ``justification``
(``minLength: 1``).  LLMs sometimes hedge by emitting speculative rules that
violate those constraints instead of omitting the rule.

Structured-output validation and publish-time normalization must agree on
what counts as a hedged rule, so the predicate and the drop helpers live in
this module and are used by both (see ``run-api.md`` rule 21b and operator
``crd-api.md`` rule 36a).
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

_SCOPES = ("namespaceScoped", "clusterScoped")


def rbac_rule_complete(rule: Any) -> bool:
    """Whether *rule* satisfies the CRD constraints on an RBAC rule.

    ``apiGroups: [""]`` stays valid: the empty string is the core API group,
    and the CRD imposes no ``minLength`` on apiGroups items.  ``resources`` and
    ``verbs`` must be non-empty lists of non-empty strings, and ``justification``
    must be a non-empty string.
    """
    if not isinstance(rule, dict):
        return False
    groups = rule.get("apiGroups")
    if not isinstance(groups, list) or not groups:
        return False
    for field in ("resources", "verbs"):
        values = rule.get(field)
        if not isinstance(values, list) or not values:
            return False
        if not all(isinstance(v, str) and v for v in values):
            return False
    justification = rule.get("justification")
    return isinstance(justification, str) and justification != ""


def drop_hedged_rbac_rules(analysis_output: Any) -> None:
    """Drop hedged RBAC rules in-place from a parsed analysis output.

    Walks ``options[].rbac.{namespaceScoped,clusterScoped}`` of a parsed
    structured-output payload and removes any rule failing
    :func:`rbac_rule_complete`, so schema validation (which enforces the same
    constraints via the operator output schema) and publish-time
    normalization see the same data.  Emptied scope lists and emptied
    ``rbac`` objects are removed: the schema treats those fields as
    optional but invalid when present and empty, so leaving them would
    fail validation before publish-time cleanup runs.
    """
    if not isinstance(analysis_output, dict):
        return
    options = analysis_output.get("options")
    if not isinstance(options, list):
        return
    for opt in options:
        if not isinstance(opt, dict):
            continue
        rbac = opt.get("rbac")
        if not isinstance(rbac, dict):
            continue
        for scope in _SCOPES:
            rules = rbac.get(scope)
            if not isinstance(rules, list):
                continue
            kept = [r for r in rules if rbac_rule_complete(r)]
            if kept:
                rbac[scope] = kept
            else:
                # The operator output schema marks these fields optional but
                # invalid when present and empty; removal keeps validation in
                # sync with publish-time normalization (run-api.md rule 21b).
                rbac.pop(scope, None)
        if not rbac:
            opt.pop("rbac", None)
