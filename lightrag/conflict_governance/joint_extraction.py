"""Optional claims channel for JSON graph extraction; old and invalid results fall back."""

import json

from lightrag.utils import remove_think_tags

JOINT_INSTRUCTION = (
    '\nAlongside the required entities and relationships include "issue_claims", an array '
    "of concrete matters in this passage. Each object has subject (the business object), "
    "predicate (the specific question being discussed), value (verbatim from quote), "
    "scope (the people or unit affected, empty if absent), quote (verbatim source span), "
    "role (proposal, reason, objection, decision, approval, withdrawal, or assertion), "
    "and reason (verbatim if present). Preserve distinct options, reasons, votes and "
    "binding decisions separately. People are not the subject of a policy they discuss. "
    "A sales pilot and a company rule have different scopes. Keep the original language. "
    "Do not infer dates. Return an empty array when the passage provides no such material."
)


def joint_claims(result):
    try:
        parsed = json.loads(remove_think_tags(result))
    except (TypeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    claims = parsed.get("issue_claims")
    # Require the original graph channels as well. A truncated/claims-only
    # response must never masquerade as a complete combined extraction.
    if not all(isinstance(parsed.get(k), list) for k in ("entities", "relationships")):
        return None
    if isinstance(claims, list):
        return json.dumps(claims, ensure_ascii=False)
    return None
