"""Versioned local prompt catalog behavior."""

from __future__ import annotations

import json
import sqlite3

from lightrag.prompt_catalog import PromptCatalog


def test_keyword_catalog_seeds_legacy_and_default_versions(tmp_path):
    catalog = PromptCatalog(tmp_path / "prompt_admin" / "prompts.sqlite3", "workspace")

    active = catalog.ensure_keyword_prompt("normalized", ["example"])

    assert active["keywords_extraction"] == "normalized"
    assert [row["version"] for row in catalog.versions()] == [2, 1]
    assert catalog.version_content(1)["keywords_extraction"].startswith("---Role---")


def test_manual_binding_survives_a_new_default(tmp_path):
    catalog = PromptCatalog(tmp_path / "prompt_admin" / "prompts.sqlite3", "workspace")
    catalog.ensure_keyword_prompt("default-v1", ["example-v1"])
    catalog.record_and_activate(
        {"keywords_extraction": "manual", "keywords_extraction_examples": ["example"]},
        action="publish",
        actor="test",
    )

    active = catalog.ensure_keyword_prompt("default-v2", ["example-v2"])

    assert active["keywords_extraction"] == "manual"


def test_existing_prompt_admin_override_is_migrated(tmp_path):
    path = tmp_path / "prompt_admin" / "prompts.sqlite3"
    path.parent.mkdir()
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE prompt_active (workspace TEXT, prompt_key TEXT, value_json TEXT)"
        )
        connection.execute(
            "INSERT INTO prompt_active VALUES (?, ?, ?)",
            ("workspace", "keywords_extraction", json.dumps("old override")),
        )
        connection.commit()

    active = PromptCatalog(path, "workspace").ensure_keyword_prompt(
        "new default", ["example"]
    )

    assert active["keywords_extraction"] == "old override"
