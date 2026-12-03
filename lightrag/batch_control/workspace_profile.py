"""Load and persist the deployment-owned workspace profile.

The profile is the single source of truth for non-prompt configuration. Prompt
contents remain the only data that is captured in a batch revision.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from lightrag.integrations.data_workflow.config import read_yaml

from .references import no_plaintext_secrets


def load(path: Path) -> dict:
    value = read_yaml(path)
    if not isinstance(value, dict) or value.get("version") != 1:
        raise ValueError("Workspace profile must use version 1")
    no_plaintext_secrets(value)
    return value


def digest(value: dict) -> str:
    import json

    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def merge_deployment(raw: dict, profile: dict) -> dict:
    """Overlay source-owned defaults without replacing batch isolation policy."""

    result = deepcopy(raw)
    for key in ("rag", "retrieval"):
        if key in profile:
            result[key] = {**result.get(key, {}), **deepcopy(profile[key])}
    if "profiles" in profile:
        result["profiles"] = {
            **result.get("profiles", {}),
            **deepcopy(profile["profiles"]),
        }
    if profile.get("recipe_file"):
        result["recipe_file"] = profile["recipe_file"]
    return result


def save(path: Path, profile: dict) -> str:
    no_plaintext_secrets(profile)
    if profile.get("version") != 1:
        raise ValueError("Workspace profile must use version 1")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        import yaml

        yaml.safe_dump(profile, handle, allow_unicode=True, sort_keys=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return digest(profile)


def prepare_update(current: dict, requested: dict) -> dict:
    """Update the global profile in place without creating model revisions."""

    result = deepcopy(requested)
    result["version"] = 1
    result["profile_id"] = current.get("profile_id", "workspace")
    result["profile_version"] = current.get("profile_version", 1)
    if "new_batch_embedding_profiles" in current:
        result["new_batch_embedding_profiles"] = deepcopy(
            current["new_batch_embedding_profiles"]
        )
    no_plaintext_secrets(result)
    return result
