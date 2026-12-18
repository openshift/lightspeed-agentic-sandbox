"""RBAC rule predicate for AnalysisResult publish normalization (OLS-3465).

The operator's ``AnalysisResult`` CRD constrains every RBAC rule:
``apiGroups``/``resources``/``verbs`` are required, non-empty lists of
strings (``apiGroups`` items may be empty — ``""`` is the core API group;
``resources``/``verbs`` items have ``MinLength=1``; item ``MaxLength`` is
253 for ``apiGroups``/``resources`` and 63 for ``verbs``; ``MaxItems`` is
20 for ``apiGroups``/``resources`` and 10 for ``verbs``); ``justification``
is a required non-empty string; an optional ``namespace`` must be a valid
RFC 1123 DNS label of at most 63 characters; and an optional
``resourceNames`` list must hold at most 50 non-empty strings of at most
253 characters.  LLMs sometimes hedge by emitting speculative rules that
violate those constraints instead of omitting the rule.  ``status.py`` drops
such rules before the status patch so a single malformed rule cannot make
the API server reject the entire analysis (see ``run-api.md`` rule 21b).

The predicate mirrors the CRD's rule schema.  Values that
``_strip_empty_values`` deletes before the patch — empty strings, lists,
and objects on optional fields — are treated as omitted and stay valid.
Any other violation drops the whole rule: ``status.py`` truncates
``justification`` (prose) after it passes, but never truncates list items
or ``namespace`` — truncating a permission-bearing name silently changes
what the rule grants.
"""

from __future__ import annotations

import re
from typing import Any

_DNS_LABEL = re.compile(r"[a-z0-9]([-a-z0-9]*[a-z0-9])?")


def rbac_rule_violation(rule: Any) -> str | None:
    """The first CRD constraint *rule* violates, or ``None`` if it is valid.

    See the module docstring for the enforced constraints. Strippable-empty
    values (empty string, list, or object) on optional fields are treated
    as omitted: ``_strip_empty_values`` deletes them before the patch.
    """
    if not isinstance(rule, dict):
        return "rule is not a JSON object"
    groups = rule.get("apiGroups")
    if not isinstance(groups, list) or not groups:
        return "apiGroups is missing or empty"
    if len(groups) > 20:
        return "apiGroups exceeds the CRD limit of 20 items"
    if not all(isinstance(g, str) for g in groups):
        return "apiGroups contains a non-string item"
    if not all(len(g) <= 253 for g in groups):
        return "apiGroups contains an item longer than 253 characters"
    for field, max_len, max_items in (("resources", 253, 20), ("verbs", 63, 10)):
        values = rule.get(field)
        if not isinstance(values, list) or not values:
            return f"{field} is missing or empty"
        if len(values) > max_items:
            return f"{field} exceeds the CRD limit of {max_items} items"
        if not all(isinstance(v, str) and v for v in values):
            return f"{field} contains an empty or non-string item"
        if not all(len(v) <= max_len for v in values):
            return f"{field} contains an item longer than {max_len} characters"
    if "resourceNames" in rule:
        names = rule["resourceNames"]
        if names not in ("", [], {}) and (
            not isinstance(names, list)
            or len(names) > 50
            or not all(isinstance(v, str) and v and len(v) <= 253 for v in names)
        ):
            return (
                "resourceNames is invalid "
                "(must hold at most 50 non-empty strings of at most 253 characters)"
            )
    if "namespace" in rule:
        namespace = rule["namespace"]
        if namespace in ("", [], {}):  # stripped before the patch
            pass
        elif not isinstance(namespace, str):
            return "namespace is not a string"
        elif len(namespace) > 63 or not _DNS_LABEL.fullmatch(namespace):
            return (
                "namespace is not a valid DNS label "
                "(max 63 characters, lowercase alphanumeric and hyphens)"
            )
    justification = rule.get("justification")
    if not isinstance(justification, str) or justification == "":
        return "justification is missing or empty"
    return None
