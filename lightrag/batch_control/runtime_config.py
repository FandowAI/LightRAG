"""Compile server-owned batch configuration into an isolated RAG startup snapshot."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Literal
from urllib.parse import urlsplit

from dotenv import dotenv_values
from pydantic import Field

from .contracts import Contract, Name
from .paths import milvus_workspace_name
from .resources import digest


class ModelProfile(Contract):
    binding: str = "openai"
    model_name: str = Field(min_length=1)
    api_url: str = Field(min_length=1)
    credential_id: Name | None = None
    key_name_of_api_key: str | None = None
    timeout: int = Field(default=180, gt=0)
    max_async: int = Field(default=8, gt=0)


class EmbeddingProfile(ModelProfile):
    dimensions: int = Field(gt=0)
    batch_size: int = Field(default=16, gt=0)
    max_tokens: int = Field(default=8192, gt=0)
    full_endpoint: bool = False


class EmbeddingReplica(Contract):
    url: str
    model: str = Field(min_length=1)
    max_async: int = Field(default=8, gt=0, le=128)
    truncate_prompt_tokens: int = Field(default=1024, gt=0)
    qwen_gguf_tokenizer: str | None = None


def pinned_embedding_settings(path: Path, batch: str, revision: str) -> dict | None:
    if not path.is_file():
        return None
    if path.resolve() != path:
        raise ValueError("Private embedding settings must not traverse symlinks")
    settings = json.loads(path.read_text(encoding="utf-8"))
    if settings["batch"] == batch and settings["revision"] == revision:
        return settings
    return None


def _bailian_governance(directory, environment, secrets):
    key = directory / "bailian.key"
    if not key.is_file() or key.resolve() != key or key.stat().st_mode & 0o077:
        raise ValueError("Expected a private, non-symlink bailian.key")
    credential = key.read_text(encoding="utf-8").strip()
    if not credential or not credential.isascii() or len(credential.split()) != 1:
        raise ValueError("Invalid bailian.key")
    secrets["KNOWLEDGE_GOVERNANCE_LLM_API_KEY"] = credential
    environment.update(
        ENABLE_KNOWLEDGE_CONFLICTS="true",
        KNOWLEDGE_BAILIAN_GOVERNANCE="true",
        KNOWLEDGE_REWRITE_LLM_ENABLED="true",
        KNOWLEDGE_DEBATE_LLM_ENABLED="true",
        KNOWLEDGE_GOVERNANCE_LLM_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1",
        KNOWLEDGE_GOVERNANCE_LLM_MODEL="qwen3.8-max",
        KNOWLEDGE_GOVERNANCE_LLM_MAX_ASYNC="200",
        KNOWLEDGE_GOVERNANCE_LLM_TIMEOUT="120",
        KNOWLEDGE_GOVERNANCE_LLM_MAX_RETRIES="3",
    )


def embedding_replica(settings: dict | None, environment: dict) -> dict | None:
    from .provider_quota.core import embedding_backend, is_embedding

    options = (settings or {}).get("embedding_replica")
    if not options:
        return None
    if not isinstance(options, dict) or not isinstance(options.get("url"), str):
        raise ValueError("Expected a private embedding replica URL")
    if not options["url"].strip():
        return None
    model = environment["EMBEDDING_MODEL"]
    route = EmbeddingReplica.model_validate({"model": model, **options})
    parsed = urlsplit(route.url)
    if (
        parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or not is_embedding(route.url)
        or embedding_backend(route.url)
        == embedding_backend(environment["EMBEDDING_BINDING_HOST"])
    ):
        raise ValueError("Expected a distinct, credential-free embedding endpoint")
    # The local forwarding profile retains the collection name while the
    # direct replica advertises the FP8 serving alias.
    if route.model.lower() not in {model.lower(), model.lower() + "-fp8"}:
        raise ValueError("Replica must serve the primary embedding model")
    if route.qwen_gguf_tokenizer is not None:
        path = Path(route.qwen_gguf_tokenizer)
        if (
            route.model != "qwen3-vl-embedding-8b"
            or route.truncate_prompt_tokens != 1024
            or not path.is_absolute()
            or not path.is_file()
        ):
            raise ValueError("Invalid Qwen GGUF model, input limit or tokenizer")
    return route.model_dump(exclude_none=True)


class RerankerProfile(ModelProfile):
    binding: Literal["cohere"] = "cohere"


@dataclass(frozen=True)
class RuntimePolicy:
    """Deployment authority supplies this policy; configuration requests cannot."""

    project_directory: Path
    python: Path
    storage_credentials_file: Path | None = None
    storage_mode: str = "neo4j_milvus"
    max_processes: int = 2
    startup_timeout: float = 120
    stop_timeout: float = 30
    heartbeat_seconds: float = 1
    health_timeout: float = 10
    governance_env_file: Path | None = None

    def __post_init__(self):
        if self.storage_mode not in {"neo4j_milvus", "local"}:
            raise ValueError("Unsupported managed storage mode")
        if (
            type(self.max_processes) is not int
            or self.max_processes < 1
            or any(
                not math.isfinite(value) or value <= 0
                for value in (
                    self.startup_timeout,
                    self.stop_timeout,
                    self.heartbeat_seconds,
                    self.health_timeout,
                )
            )
        ):
            raise ValueError("Runtime capacity and deadlines must be positive")
        if self.health_timeout <= 2 * self.heartbeat_seconds:
            raise ValueError("Health deadline must exceed two heartbeat intervals")
        if not self.project_directory.is_absolute() or not self.python.is_absolute():
            raise ValueError("Runtime project and interpreter must be absolute")


def fingerprint(project: Path) -> dict:
    """Pin actual Python sources, dependency lock and installed distributions."""
    hasher = hashlib.sha256()
    for path in sorted((project / "lightrag").rglob("*.py")):
        hasher.update(str(path.relative_to(project)).encode())
        hasher.update(path.read_bytes())
    lock = project / "uv.lock"
    packages = sorted(
        {
            (
                distribution.metadata["Name"].lower().replace("_", "-"),
                distribution.version,
            )
            for distribution in importlib.metadata.distributions()
            if distribution.metadata["Name"]
        }
    )
    return {
        "source_sha256": hasher.hexdigest(),
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "installed_sha256": digest(packages),
        "python": list(sys.version_info[:3]),
    }


def selected_fingerprint(policy: RuntimePolicy) -> dict:
    environment = clean_environment(policy.project_directory)
    result = subprocess.run(
        [
            str(policy.python),
            "-c",
            "import json,sys; from pathlib import Path; "
            "from lightrag.batch_control.runtime_config import fingerprint; "
            "print(json.dumps(fingerprint(Path(sys.argv[1]))))",
            str(policy.project_directory),
        ],
        cwd=policy.project_directory,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    return json.loads(result.stdout)


def clean_environment(project: Path) -> dict[str, str]:
    """Do not inherit storage overrides, model secrets, Python hooks or startup flags."""
    environment = {
        key: os.environ[key]
        for key in ("PATH", "HOME", "LANG", "LC_ALL", "TIKTOKEN_CACHE_DIR")
        if key in os.environ
    }
    environment.update(
        PYTHONPATH=str(project), PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1"
    )
    return environment


def _credential(control, actor, profile) -> str:
    if profile.credential_id is None:
        if profile.key_name_of_api_key is not None:
            raise ValueError("A key variable requires a credential reference")
        return ""
    control.allow(actor, "use_credential", profile.credential_id)
    if not profile.key_name_of_api_key:
        raise ValueError("Credential profiles must name their key variable")
    path = control.catalog.credentials[profile.credential_id]
    value = dotenv_values(path, interpolate=False).get(profile.key_name_of_api_key)
    if not value or not value.strip():
        raise ValueError("A referenced model credential is missing or empty")
    return value


def _profile(control, actor, reference, model_type, *, snapshot=None):
    control.allow(actor, "use_profile", reference)
    profiles = control.catalog.profiles if snapshot is None else snapshot
    profile = model_type.model_validate(profiles[reference])
    endpoint = urlsplit(profile.api_url)
    if (
        profile.binding != ("cohere" if model_type is RerankerProfile else "openai")
        or endpoint.scheme not in {"http", "https"}
        or not endpoint.hostname
        or endpoint.username
        or endpoint.password
        or endpoint.query
        or endpoint.fragment
    ):
        raise ValueError(
            "Managed RAG supports credential-free OpenAI-compatible base URLs"
        )
    if isinstance(profile, EmbeddingProfile) and profile.full_endpoint:
        if endpoint.path != "/v1/embedding":
            raise ValueError("Full embedding endpoint must use /v1/embedding")
    if isinstance(profile, RerankerProfile) and endpoint.path != "/v1/rerank":
        raise ValueError("Reranker profile must use /v1/rerank")
    return profile


def compile_startup(
    control, actor, batch, revision, document, manifest, policy, *, index_purpose="rag"
):
    """Refuse unsupported settings rather than launch a process with ignored values."""
    # Chunking and model settings are deployment-owned. A revision may still
    # contain an older snapshot for prompt/recovery purposes, but it must not
    # silently override the current Workspace Profile at runtime.
    rag = control.effective_rag(document)
    from .bindings import BindingStore

    binding_record = BindingStore(control.registry).get(batch["id"])
    binding = binding_record["binding"] if binding_record else None
    from .index_rebuild.authority import effective_storage_binding, for_manifest

    if index_purpose not in {"rag", "index_build", "index_preflight"}:
        raise ValueError("Unsupported index runtime purpose")
    index_record = for_manifest(
        control.registry, batch, revision, manifest, purpose=index_purpose
    )
    if index_record:
        vector = index_record["binding"]
        if (
            vector["storage_mode"] != policy.storage_mode
            or vector["embedding_profile"] != rag.embedding_profile
            or vector["embedding_profile_sha256"]
            != digest(manifest["execution"]["rag_profiles"][rag.embedding_profile])
        ):
            raise ValueError(
                "Vector binding differs from its immutable embedding profile"
            )
        if binding_record and binding_record["state"] != "adopted":
            raise ValueError("Complete source adoption before rebuilding its vectors")
        binding = effective_storage_binding(binding, vector)
    if (
        binding_record
        and manifest["sources"].get("storage_binding_digest")
        != binding_record["digest"]
    ):
        raise ValueError("Revision does not own its adopted storage binding")
    if binding and binding["storage_mode"] != policy.storage_mode:
        raise ValueError("Adopted storage backend differs from the deployment policy")
    strategies = {
        "fixed_token": "F",
        "recursive_character": "R",
        "semantic_vector": "V",
        "paragraph_semantic": "P",
    }
    if rag.chunking_strategy not in strategies:
        raise ValueError("Unsupported managed chunking strategy")
    selector = strategies[rag.chunking_strategy]
    legacy_selector = rag.legacy_parser_selector or selector
    if not rag.model_profiles:
        raise ValueError("Managed runtime requires an explicit model profile")
    if (
        control.workspace_profile_file is None
        and control.catalog.profile_snapshot(rag)
        != manifest["execution"]["rag_profiles"]
    ):
        raise ValueError("Model profile changed; register a new configuration revision")
    paths = control.paths
    runtime_root = paths.under(paths.runtime_root, "rag", batch["namespace"])
    if any(
        path != path.resolve()
        for path in (
            runtime_root,
            *(runtime_root / name for name in ("storage", "inputs", "logs")),
        )
    ):
        raise ValueError("Runtime directories must not traverse symlinks")
    environment = {
        "WORKSPACE": batch["workspace"],
        "LIGHTRAG_MANAGED_BATCH_ID": batch["id"],
        "LIGHTRAG_BATCH_REGISTRY": str(paths.registry),
        "WORKING_DIR": str(runtime_root / "storage"),
        "INPUT_DIR": str(runtime_root / "inputs"),
        "LOG_DIR": str(runtime_root / "logs"),
        "WORKERS": "1",
        "LIGHTRAG_KV_STORAGE": "JsonKVStorage",
        "LIGHTRAG_DOC_STATUS_STORAGE": "JsonDocStatusStorage",
        "LIGHTRAG_GRAPH_STORAGE": "Neo4JStorage"
        if policy.storage_mode == "neo4j_milvus"
        else "NetworkXStorage",
        "LIGHTRAG_VECTOR_STORAGE": "MilvusVectorDBStorage"
        if policy.storage_mode == "neo4j_milvus"
        else "NanoVectorDBStorage",
        "CHUNK_SIZE": str(rag.chunk_size),
        "LIGHTRAG_BATCH_CHUNKING_STRATEGY": rag.chunking_strategy,
        "CHUNK_OVERLAP_SIZE": str(rag.chunk_overlap_size),
        "LIGHTRAG_PARSER": f"*:{rag.parse_engine}-te{selector},*:legacy-{legacy_selector}",
        "CHUNK_P_SIZE": str(rag.chunk_size),
        "CHUNK_P_OVERLAP_SIZE": str(rag.chunk_overlap_size),
        "CHUNK_R_SIZE": str(rag.chunk_size),
        "CHUNK_R_OVERLAP_SIZE": str(rag.chunk_overlap_size),
        "CHUNK_V_SIZE": str(rag.chunk_size),
        "CHUNK_V_OVERLAP_SIZE": str(rag.chunk_overlap_size),
        "LIGHTRAG_DATA_WORKFLOW_CONFIG_ROOT": str(paths.config_root / "business"),
        "MAX_PARALLEL_INSERT": str(rag.max_parallel_insert),
        "MAX_PARALLEL_PARSE_NATIVE": str(rag.max_parallel_parse_native),
        "RERANK_BINDING": "cohere" if rag.rerank_enabled else "null",
        "RERANK_MODEL": rag.rerank_model,
        "RERANK_BINDING_HOST": rag.rerank_binding_host,
        "RERANK_ENABLE_CHUNKING": str(rag.rerank_enable_chunking).lower(),
        "RERANK_MAX_TOKENS_PER_DOC": str(rag.rerank_max_tokens_per_doc),
        "MIN_RERANK_SCORE": str(rag.min_rerank_score),
        "VLM_PROCESS_ENABLE": "true" if "vlm" in rag.role_profiles else "false",
        "PROMPT_DIR": str(policy.project_directory / "prompts"),
        "LIGHTRAG_BATCH_OUTPUT_DIR": str(paths.runtime_root / "retrieval"),
        "ENTITY_EXTRACTION_USE_JSON": str(rag.entity_extraction_use_json).lower(),
        "SUMMARY_LANGUAGE": rag.summary_language,
        "ENTERPRISE_KNOWLEDGE_ENABLED": str(rag.enterprise_knowledge_enabled).lower(),
        "ENABLE_LLM_CACHE": str(rag.enable_llm_cache).lower(),
        "ENABLE_LLM_CACHE_FOR_EXTRACT": str(
            rag.enable_llm_cache_for_entity_extract
        ).lower(),
        "EMBEDDING_SEND_DIM": str(rag.embedding_send_dim).lower(),
    }
    marker = runtime_root / "storage" / batch["workspace"] / "managed-pg.json"
    if marker.exists():
        if binding or policy.storage_mode != "neo4j_milvus":
            raise ValueError(
                "Managed PG rows require an unadopted Neo4j/Milvus workspace"
            )
        environment.update(
            LIGHTRAG_KV_STORAGE="ManagedPGKVStorage",
            LIGHTRAG_DOC_STATUS_STORAGE="ManagedPGDocStatusStorage",
            LIGHTRAG_MANAGED_SQLITE_LLM_CACHE="1",
        )
    chunking_params = rag.chunking_params
    if rag.chunking_strategy == "fixed_token":
        if "split_by_character" in chunking_params:
            environment["CHUNK_F_SPLIT_BY_CHARACTER"] = str(
                chunking_params["split_by_character"]
            )
        if "split_by_character_only" in chunking_params:
            environment["CHUNK_F_SPLIT_BY_CHARACTER_ONLY"] = str(
                chunking_params["split_by_character_only"]
            ).lower()
    elif rag.chunking_strategy == "recursive_character":
        if "separators" in chunking_params:
            environment["CHUNK_R_SEPARATORS"] = json.dumps(
                chunking_params["separators"], ensure_ascii=False
            )
    elif rag.chunking_strategy == "semantic_vector":
        if "breakpoint_threshold_type" in chunking_params:
            environment["CHUNK_V_BREAKPOINT_THRESHOLD_TYPE"] = str(
                chunking_params["breakpoint_threshold_type"]
            )
        if "breakpoint_threshold_amount" in chunking_params:
            environment["CHUNK_V_BREAKPOINT_THRESHOLD_AMOUNT"] = str(
                chunking_params["breakpoint_threshold_amount"]
            )
        if "buffer_size" in chunking_params:
            environment["CHUNK_V_BUFFER_SIZE"] = str(chunking_params["buffer_size"])
    elif rag.chunking_strategy == "paragraph_semantic":
        if "drop_references" in chunking_params:
            environment["CHUNK_P_DROP_REFERENCES"] = str(
                chunking_params["drop_references"]
            ).lower()
    if rag.entity_type_prompt_file:
        environment["ENTITY_TYPE_PROMPT_FILE"] = rag.entity_type_prompt_file
    if rag.identity_registry_file:
        environment["ENTITY_IDENTITY_REGISTRY_FILE"] = str(
            Path(rag.identity_registry_file).expanduser().resolve()
        )
    optional_environment = {
        "MAX_GLEANING": rag.max_gleaning,
        "MAX_EXTRACTION_RECORDS": rag.max_extraction_records,
        "MAX_EXTRACTION_ENTITIES": rag.max_extraction_entities,
        "FORCE_LLM_SUMMARY_ON_MERGE": rag.force_llm_summary_on_merge,
        "SUMMARY_MAX_TOKENS": rag.summary_max_tokens,
        "SUMMARY_CONTEXT_SIZE": rag.summary_context_size,
        "SUMMARY_LENGTH_RECOMMENDED": rag.summary_length_recommended,
        "EMBEDDING_CHUNK_OVERLAP_TOKEN_SIZE": rag.embedding_chunk_overlap_token_size,
    }
    environment.update(
        {
            key: str(value)
            for key, value in optional_environment.items()
            if value is not None
        }
    )
    if binding:
        environment.update(binding["environment"])
        environment["WORKING_DIR"] = binding["working_directory"]
        environment["INPUT_DIR"] = binding["input_directory"]
        for name, resource in binding["resources"].items():
            from .adoption_resources import resource_sha256

            path = Path(resource["path"])
            if (
                not path.is_absolute()
                or path != path.resolve()
                or resource_sha256(path) != resource["sha256"]
                or path.is_dir() != (resource["kind"] == "directory")
            ):
                raise ValueError("Adopted runtime resource changed")
            if environment.get(name) != resource["path"]:
                raise ValueError("Adopted runtime resource binding changed")
        if binding["retrieval_directory"]:
            default_root = (
                Path(binding["working_directory"])
                / batch["workspace"]
                / "batch_retrieval"
            )
            if Path(binding["retrieval_directory"]) == default_root:
                environment.pop("LIGHTRAG_BATCH_OUTPUT_DIR", None)
            else:
                if Path(binding["retrieval_directory"]).name != batch["workspace"]:
                    raise ValueError(
                        "Adopted retrieval root does not contain its workspace"
                    )
                environment["LIGHTRAG_BATCH_OUTPUT_DIR"] = str(
                    Path(binding["retrieval_directory"]).parent
                )
    environment["LIGHTRAG_PARSER"] = (
        f"*:{rag.parse_engine}-te{selector},*:legacy-{legacy_selector}"
    )
    secrets = {}
    if policy.governance_env_file is not None and index_purpose == "rag":
        if not policy.governance_env_file.is_file():
            raise ValueError("Missing deployment governance environment file")
        settings = dotenv_values(policy.governance_env_file, interpolate=False)
        for key in (
            "ENABLE_KNOWLEDGE_CONFLICTS",
            "KNOWLEDGE_ISSUE_AUTO_DISCOVER",
            "KNOWLEDGE_ISSUE_AUTO_PROMOTE",
            "KNOWLEDGE_ISSUE_JOINT_EXTRACTION",
            "KNOWLEDGE_ISSUE_PROMOTE_MIN_DOCS",
            "KNOWLEDGE_TOPIC_SUPPLEMENT",
            "KNOWLEDGE_TOPIC_WORKERS",
            "KNOWLEDGE_REWRITE_MAX_BLOCKS",
            "KNOWLEDGE_REWRITE_CONTEXT_TOKENS",
            "KNOWLEDGE_REWRITE_OUTPUT_RESERVE",
            "KNOWLEDGE_CLAIM_WORKERS",
            "KNOWLEDGE_CONFLICT_AUTO_DEBATE",
            "KNOWLEDGE_CONFLICT_DEBATE_CONCURRENCY",
            "KNOWLEDGE_REWRITE_REVIEW",
            "KNOWLEDGE_REWRITE_LLM_ENABLED",
            "KNOWLEDGE_DEBATE_LLM_ENABLED",
            "KNOWLEDGE_GOVERNANCE_LLM_BASE_URL",
            "KNOWLEDGE_GOVERNANCE_LLM_MODEL",
            "KNOWLEDGE_GOVERNANCE_LLM_MAX_ASYNC",
            "KNOWLEDGE_GOVERNANCE_LLM_TIMEOUT",
            "KNOWLEDGE_GOVERNANCE_LLM_MAX_RETRIES",
        ):
            if settings.get(key):
                environment[key] = settings[key]
        if endpoint := environment.get("KNOWLEDGE_GOVERNANCE_LLM_BASE_URL"):
            target = urlsplit(endpoint)
            if (
                target.scheme not in {"https", "http"}
                or not target.hostname
                or target.username
                or target.password
                or target.query
                or target.fragment
            ):
                raise ValueError("Invalid governance model base URL")
        key = "KNOWLEDGE_GOVERNANCE_LLM_API_KEY"
        if settings.get(key):
            secrets[key] = settings[key]
    storage_keys = {
        "NEO4J_URI",
        "NEO4J_USERNAME",
        "NEO4J_PASSWORD",
        "NEO4J_DATABASE",
        "MILVUS_URI",
        "MILVUS_USER",
        "MILVUS_PASSWORD",
        "MILVUS_TOKEN",
        "MILVUS_DB_NAME",
    }
    if policy.storage_credentials_file is not None:
        values = dotenv_values(policy.storage_credentials_file, interpolate=False)
        if any(values.get(key) for key in ("NEO4J_WORKSPACE", "MILVUS_WORKSPACE")):
            raise ValueError("Storage workspace overrides would break batch isolation")
        for key in storage_keys:
            if values.get(key):
                if key.endswith("_URI"):
                    endpoint = urlsplit(values[key])
                    if (
                        endpoint.username
                        or endpoint.password
                        or endpoint.query
                        or endpoint.fragment
                    ):
                        raise ValueError(
                            "Database endpoints must not embed credentials"
                        )
                (
                    secrets
                    if any(part in key for part in ("PASSWORD", "TOKEN"))
                    else environment
                )[key] = values[key]
    if policy.storage_mode == "neo4j_milvus" and not all(
        environment.get(key) for key in ("NEO4J_URI", "MILVUS_URI")
    ):
        raise ValueError("Explicit Neo4j and Milvus endpoints are required")
    profiles = {
        name: _profile(control, actor, reference, ModelProfile)
        for name, reference in rag.model_profiles.items()
    }
    primary = (
        profiles["primary"]
        if "primary" in profiles
        else profiles[rag.role_profiles.get("query", sorted(profiles)[0])]
    )
    environment.update(
        LLM_BINDING=primary.binding,
        LLM_BINDING_HOST=primary.api_url,
        LLM_MODEL=primary.model_name,
        LLM_TIMEOUT=str(primary.timeout),
        MAX_ASYNC_LLM=str(primary.max_async),
    )
    secrets["LLM_BINDING_API_KEY"] = _credential(control, actor, primary)
    for role in ("query", "extract", "keyword", "vlm"):
        model = (
            profiles[rag.role_profiles[role]] if role in rag.role_profiles else primary
        )
        prefix = role.upper()
        environment.update(
            {
                f"{prefix}_LLM_BINDING": model.binding,
                f"{prefix}_LLM_BINDING_HOST": model.api_url,
                f"{prefix}_LLM_MODEL": model.model_name,
                f"{prefix}_LLM_TIMEOUT": str(model.timeout),
                f"{prefix}_MAX_ASYNC_LLM": str(
                    rag.role_concurrency.get(role, model.max_async)
                ),
            }
        )
        secrets[f"{prefix}_LLM_BINDING_API_KEY"] = _credential(control, actor, model)
    snapshots = manifest["execution"]["rag_profiles"]
    embedding = _profile(
        control,
        actor,
        rag.embedding_profile,
        EmbeddingProfile,
        snapshot=snapshots if rag.pin_embedding_profile or index_record else None,
    )
    reranker = None
    if rag.reranker_profile:
        reranker = _profile(
            control, actor, rag.reranker_profile, RerankerProfile, snapshot=snapshots
        )
        environment.update(
            RERANK_BINDING="cohere",
            RERANK_MODEL=reranker.model_name,
            RERANK_BINDING_HOST=reranker.api_url,
        )
        secrets["RERANK_BINDING_API_KEY"] = _credential(control, actor, reranker)
    if embedding.full_endpoint:
        environment.update(
            EMBEDDING_OPENAI_ENDPOINT=embedding.api_url,
            EMBEDDING_USE_BASE64="false",
            EMBEDDING_SEND_DIM="false",
        )
    if index_record and {
        "model": embedding.model_name,
        "dimensions": embedding.dimensions,
    } != {"model": vector["embedding_model"], "dimensions": vector["dimensions"]}:
        raise ValueError(
            "Vector binding embedding space differs from its selected profile"
        )
    if (
        binding
        and {"model": embedding.model_name, "dimensions": embedding.dimensions}
        != binding["embedding"]
    ):
        raise ValueError("Adopted embedding space cannot be changed without rebuilding")
    environment.update(
        EMBEDDING_BINDING=embedding.binding,
        EMBEDDING_BINDING_HOST=embedding.api_url,
        EMBEDDING_MODEL=embedding.model_name,
        EMBEDDING_DIM=str(embedding.dimensions),
        EMBEDDING_BATCH_NUM=str(embedding.batch_size),
        EMBEDDING_FUNC_MAX_ASYNC=str(embedding.max_async),
        EMBEDDING_TOKEN_LIMIT=str(embedding.max_tokens),
    )
    secrets["EMBEDDING_BINDING_API_KEY"] = _credential(control, actor, embedding)
    bridge = control.catalog.bridge(paths, batch, document)
    bridge["workflow_config"] = str(
        paths.revision(batch["id"], revision) / "data_workflow_job.yaml"
    )
    provider_profiles = [*profiles.values(), embedding]
    if reranker:
        provider_profiles.append(reranker)
    startup = {
        "schema_version": 1,
        "purpose": index_purpose,
        "data_batch_id": batch["id"],
        "workspace": batch["workspace"],
        "config_revision_id": revision,
        "rag_digest": manifest["components"]["rag"],
        "environment": environment,
        "bridge": bridge,
        "credential_references": sorted(
            {
                profile.credential_id
                for profile in provider_profiles
                if profile.credential_id
            }
        ),
        "runtime_fingerprint": selected_fingerprint(policy),
        "project_directory": str(policy.project_directory),
        "python": str(policy.python),
        "storage_mode": policy.storage_mode,
        "heartbeat_seconds": policy.heartbeat_seconds,
    }
    from .provider_quota.wiring import runtime_spec

    urls = [profile.api_url for profile in provider_profiles]
    if index_purpose == "rag":
        path = paths.under(
            paths.runtime_root,
            "batch-runtime",
            batch["namespace"],
            "embedding-cache.json",
        )
        settings = pinned_embedding_settings(path, batch["id"], revision)
        if settings and settings.get("local_governance") is True:
            if settings.get("bailian_governance") or settings.get("bailian_paused"):
                raise ValueError("Conflicting governance routes")
            secrets.pop("KNOWLEDGE_GOVERNANCE_LLM_API_KEY", None)
            environment.update(
                ENABLE_KNOWLEDGE_CONFLICTS="true",
                KNOWLEDGE_LOCAL_GOVERNANCE="true",
                KNOWLEDGE_GOVERNANCE_LLM_BASE_URL="http://127.0.0.1:29733/v1",
                KNOWLEDGE_GOVERNANCE_LLM_MODEL="qwen38-flash-next-29733",
                KNOWLEDGE_GOVERNANCE_LLM_MAX_ASYNC="128",
                KNOWLEDGE_REWRITE_CONTEXT_TOKENS="32768",
                KNOWLEDGE_REWRITE_LLM_ENABLED="true",
                KNOWLEDGE_DEBATE_LLM_ENABLED="true",
            )
        if settings and settings.get("bailian_governance") is True:
            _bailian_governance(path.parent, environment, secrets)
        replica = embedding_replica(settings, environment)
        if replica:
            startup["embedding_replica"] = replica
            urls.append(replica["url"])
    if governance_url := environment.get("KNOWLEDGE_GOVERNANCE_LLM_BASE_URL"):
        urls.append(governance_url)
    startup["provider_admission"] = runtime_spec(control, batch["id"], urls)
    if binding_record:
        startup["storage_binding"] = binding_record["binding"]
        startup["storage_binding_digest"] = binding_record["digest"]
    if index_record:
        startup["index_binding"] = vector
        startup["index_binding_digest"] = index_record["digest"]
        if policy.storage_mode == "neo4j_milvus":
            environment["MILVUS_WORKSPACE"] = vector["vector_workspace"]
    elif index_purpose == "index_build":
        raise ValueError("An index build requires its declared vector binding")
    if policy.storage_mode == "neo4j_milvus" and not binding:
        workspace = batch["workspace"]
        vector_name = milvus_workspace_name(workspace)
        if vector_name != workspace:
            environment["MILVUS_WORKSPACE"] = vector_name
    return startup, {
        **clean_environment(policy.project_directory),
        **environment,
        **secrets,
    }
