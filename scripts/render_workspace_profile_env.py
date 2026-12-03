#!/usr/bin/env python3
"""Render non-secret workspace profile values for the source server."""

from __future__ import annotations

import argparse
import shlex
from pathlib import Path

from lightrag.batch_control.workspace_profile import load


def render(profile: dict) -> dict[str, str]:
    rag = profile["rag"]
    profiles = profile["profiles"]
    logical = rag.get("model_profiles", {})
    primary_ref = logical.get("primary") or next(iter(logical.values()))
    primary = profiles[primary_ref]
    result = {
        "LLM_BINDING": primary["binding"],
        "LLM_BINDING_HOST": primary["api_url"],
        "LLM_MODEL": primary["model_name"],
        "LLM_TIMEOUT": str(primary.get("timeout", 240)),
        "MAX_ASYNC_LLM": str(primary.get("max_async", 8)),
        "ENTITY_EXTRACTION_USE_JSON": str(
            rag.get("entity_extraction_use_json", False)
        ).lower(),
        "SUMMARY_LANGUAGE": str(rag.get("summary_language", "English")),
        "ENTERPRISE_KNOWLEDGE_ENABLED": str(
            rag.get("enterprise_knowledge_enabled", False)
        ).lower(),
        "ENABLE_LLM_CACHE": str(rag.get("enable_llm_cache", True)).lower(),
        "ENABLE_LLM_CACHE_FOR_EXTRACT": str(
            rag.get("enable_llm_cache_for_entity_extract", True)
        ).lower(),
        "EMBEDDING_SEND_DIM": str(rag.get("embedding_send_dim", False)).lower(),
        "PROMPT_DIR": str(
            profile.get("prompt_dir", "/root/MasterRAG/LightRAG/prompts")
        ),
    }
    for key in ("entity_type_prompt_file", "identity_registry_file"):
        if rag.get(key):
            result[
                "ENTITY_TYPE_PROMPT_FILE"
                if key == "entity_type_prompt_file"
                else "ENTITY_IDENTITY_REGISTRY_FILE"
            ] = str(rag[key])
    if rag.get("legacy_parser_selector"):
        native_selector = {
            "token": "F",
            "fixed_token": "F",
            "recursive_character": "R",
            "semantic_vector": "V",
            "paragraph_semantic": "P",
        }[rag.get("chunking_strategy", "paragraph_semantic")]
        selector = rag["legacy_parser_selector"]
        result["LIGHTRAG_PARSER"] = (
            f"*:{rag.get('parse_engine', 'native')}-te{native_selector},*:legacy-{selector}"
        )
    role_profiles = rag.get("role_profiles", {})
    for role in ("extract", "keyword", "query", "vlm"):
        ref = role_profiles.get(role, "primary")
        ref = logical.get(ref, ref)
        model = profiles[ref]
        prefix = role.upper()
        result.update(
            {
                f"{prefix}_LLM_BINDING": model["binding"],
                f"{prefix}_LLM_BINDING_HOST": model["api_url"],
                f"{prefix}_LLM_MODEL": model["model_name"],
                f"{prefix}_LLM_TIMEOUT": str(model.get("timeout", 240)),
                f"{prefix}_MAX_ASYNC_LLM": str(
                    rag.get("role_concurrency", {}).get(role, model.get("max_async", 8))
                ),
            }
        )
    embedding = profiles[rag["embedding_profile"]]
    result.update(
        {
            "EMBEDDING_BINDING": embedding["binding"],
            "EMBEDDING_BINDING_HOST": embedding["api_url"],
            "EMBEDDING_MODEL": embedding["model_name"],
            "EMBEDDING_DIM": str(embedding["dimensions"]),
            "EMBEDDING_BATCH_NUM": str(embedding.get("batch_size", 16)),
            "EMBEDDING_FUNC_MAX_ASYNC": str(embedding.get("max_async", 8)),
            "EMBEDDING_TOKEN_LIMIT": str(embedding.get("max_tokens", 8192)),
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True, type=Path)
    args = parser.parse_args()
    for key, value in render(load(args.profile)).items():
        print(f"export {key}={shlex.quote(value)}")


if __name__ == "__main__":
    main()
