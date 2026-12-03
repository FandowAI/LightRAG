"""Typed identities, configuration groups and future admission ports."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Annotated, Literal, Protocol
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

Name = Annotated[
    str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
]
Group = Literal["rag", "recipe", "bridge"]


def identifier(kind: str) -> str:
    if kind not in {"batch", "rev", "op", "task", "adoption", "backup"}:
        raise ValueError("Unsupported identity kind")
    return f"{kind}-{uuid.uuid4().hex}"


class Contract(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, allow_inf_nan=False
    )


class BatchRecord(Contract):
    id: Name
    workspace: Name
    namespace: Annotated[str, Field(pattern=r"^[a-f0-9]{16}$")]
    name: str
    active: Name
    desired: Name | None = None
    pending: Name | None = None
    index_state: Literal["unprovisioned", "empty", "populated", "unknown"]
    lifecycle: Literal["registered", "provisioning", "ready", "failed"] = "registered"


class ApplyOperation(Contract):
    id: Name
    data_batch_id: Name
    config_revision_id: Name
    status: Literal["applied", "pending_restart", "failed"]
    requires_restart: bool


class RagConfig(Contract):
    # Adapter-neutral startup values; server environment compilation belongs to phase 2.
    parse_engine: Literal["native", "mineru", "docling", "legacy"] = "native"
    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap_size: int = Field(default=100, ge=0)
    chunking_strategy: Literal[
        "fixed_token", "recursive_character", "semantic_vector", "paragraph_semantic"
    ] = "semantic_vector"
    # Parameters belonging to the selected strategy.  Keeping these in the
    # deployment profile avoids creating a second batch-owned chunking file.
    chunking_params: dict[str, JsonValue] = Field(default_factory=dict)
    max_parallel_insert: int = Field(default=3, gt=0)
    max_parallel_parse_native: int = Field(default=5, gt=0)
    model_profiles: dict[Name, Name] = Field(default_factory=dict)
    role_profiles: dict[Literal["extract", "keyword", "query", "vlm"], Name] = Field(
        default_factory=dict
    )
    role_concurrency: dict[
        Literal["extract", "keyword", "query", "vlm"], Annotated[int, Field(gt=0)]
    ] = Field(default_factory=dict)
    embedding_profile: Name
    pin_embedding_profile: bool = False
    reranker_profile: Name | None = None
    rerank_enabled: bool = True
    rerank_model: str = Field(default="bce-reranker-base_v1", min_length=1)
    rerank_binding_host: str = Field(
        default="http://127.0.0.1:9623/rerank", min_length=1
    )
    rerank_enable_chunking: bool = True
    rerank_max_tokens_per_doc: int = Field(default=192, ge=64)
    min_rerank_score: float = Field(default=0.0, ge=0)

    # These fields are accepted in legacy revision documents for compatibility;
    # managed deployments overlay them from the global Workspace Profile.
    entity_extraction_use_json: bool = False
    summary_language: str = Field(default="English", min_length=1)
    enterprise_knowledge_enabled: bool = False
    entity_type_prompt_file: str | None = None
    identity_registry_file: str | None = None
    enable_llm_cache: bool = True
    enable_llm_cache_for_entity_extract: bool = True
    embedding_send_dim: bool = False
    legacy_parser_selector: Literal["R", "P"] | None = None
    max_gleaning: int | None = Field(default=None, ge=0)
    max_extraction_records: int | None = Field(default=None, gt=0)
    max_extraction_entities: int | None = Field(default=None, gt=0)
    force_llm_summary_on_merge: int | None = Field(default=None, ge=0)
    summary_max_tokens: int | None = Field(default=None, gt=0)
    summary_context_size: int | None = Field(default=None, gt=0)
    summary_length_recommended: int | None = Field(default=None, gt=0)
    embedding_chunk_overlap_token_size: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def coherent(self):
        if self.chunk_overlap_size >= self.chunk_size:
            raise ValueError("Chunk overlap must be smaller than chunk size")
        if set(self.role_profiles.values()) - set(self.model_profiles):
            raise ValueError("RAG role references an unknown model profile")
        endpoint = urlsplit(self.rerank_binding_host)
        if (
            endpoint.scheme != "http"
            or endpoint.hostname not in {"127.0.0.1", "localhost", "::1"}
            or endpoint.port is None
            or endpoint.path != "/rerank"
            or endpoint.username
            or endpoint.password
            or endpoint.query
            or endpoint.fragment
        ):
            raise ValueError("Managed rerank endpoint must be a local /rerank URL")
        _validate_chunking_params(self.chunking_strategy, self.chunking_params)
        return self


def _validate_chunking_params(strategy: str, params: dict[str, JsonValue]) -> None:
    """Validate the small, JSON-safe parameter surface exposed by the profile UI."""

    allowed = {
        "fixed_token": {"split_by_character", "split_by_character_only"},
        "recursive_character": {"separators"},
        "semantic_vector": {
            "breakpoint_threshold_type",
            "breakpoint_threshold_amount",
            "buffer_size",
        },
        "paragraph_semantic": {"drop_references"},
    }[strategy]
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(
            f"Unsupported {strategy} chunking parameter(s): {', '.join(sorted(unknown))}"
        )
    if "split_by_character" in params and not isinstance(
        params["split_by_character"], str
    ):
        raise ValueError("split_by_character must be a string")
    if "split_by_character_only" in params and not isinstance(
        params["split_by_character_only"], bool
    ):
        raise ValueError("split_by_character_only must be a boolean")
    if "separators" in params and (
        not isinstance(params["separators"], list)
        or not all(isinstance(item, str) for item in params["separators"])
    ):
        raise ValueError("separators must be a list of strings")
    threshold_types = {"percentile", "standard_deviation", "interquartile", "gradient"}
    if (
        "breakpoint_threshold_type" in params
        and params["breakpoint_threshold_type"] not in threshold_types
    ):
        raise ValueError("Unsupported breakpoint_threshold_type")
    if "breakpoint_threshold_amount" in params:
        amount = params["breakpoint_threshold_amount"]
        if (
            isinstance(amount, bool)
            or not isinstance(amount, (int, float))
            or amount <= 0
        ):
            raise ValueError("breakpoint_threshold_amount must be greater than zero")
        if (
            params.get("breakpoint_threshold_type") in {"percentile", "gradient"}
            and amount > 100
        ):
            raise ValueError(
                "breakpoint_threshold_amount must be within (0, 100] for percentile/gradient"
            )
    if "buffer_size" in params:
        buffer_size = params["buffer_size"]
        if (
            isinstance(buffer_size, bool)
            or not isinstance(buffer_size, int)
            or buffer_size < 1
        ):
            raise ValueError("buffer_size must be a positive integer")
    if "drop_references" in params and not isinstance(params["drop_references"], bool):
        raise ValueError("drop_references must be a boolean")


class BridgeConfig(Contract):
    environment_id: Name
    credential_id: Name | None = None
    input_ids: list[Name] = Field(default_factory=list)
    records_path: list[str | int] = Field(default_factory=list)
    max_input_bytes: int = Field(default=67108864, gt=0)
    max_records: int = Field(default=10000, gt=0)
    max_active_jobs: int = Field(default=1, gt=0)
    timeout_seconds: float | None = Field(default=None, gt=0)


class Configuration(Contract):
    schema_version: Literal[1] = 1
    rag: RagConfig
    retrieval: dict[str, JsonValue]
    recipe: dict[str, JsonValue]
    bridge: BridgeConfig


@dataclass(frozen=True)
class Environment:
    project_directory: str
    python: str
    code_revision: str
    dependency_revision: str


class TaskSource(Contract):
    data_batch_id: Name
    type: Literal["retrieval", "directory", "index"]
    retrieval_job_id: Name | None = None
    input_ids: list[Name] = Field(default_factory=list)

    @model_validator(mode="after")
    def coherent(self):
        if self.type == "retrieval" and (
            self.retrieval_job_id is None or self.input_ids
        ):
            raise ValueError(
                "Retrieval source requires one retrieval job and no input references"
            )
        if self.type == "directory" and (
            self.retrieval_job_id is not None or not self.input_ids
        ):
            raise ValueError(
                "Directory source requires nonempty input references and no retrieval job"
            )
        if self.type == "index" and (
            self.retrieval_job_id is not None or self.input_ids
        ):
            raise ValueError(
                "Index source does not accept input or retrieval references"
            )
        return self


class AdmissionRequest(Contract):
    task_id: Name
    data_batch_id: Name
    config_revision_id: Name
    kind: Literal["rag_process", "ingest", "retrieval", "distillation", "model_request"]
    provider_group: Name | None = None
    units: int = Field(default=1, gt=0)
    estimated_tokens: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def model_budget(self):
        if self.kind == "model_request" and self.provider_group is None:
            raise ValueError(
                "Model admission requires a shared provider/credential group"
            )
        if self.kind != "model_request" and self.estimated_tokens is not None:
            raise ValueError("Token estimates only apply to model request admission")
        return self


class AdmissionDecision(Contract):
    state: Literal["queued", "granted", "rejected"]
    lease_id: Name | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def lease(self):
        if (self.state == "granted") != (self.lease_id is not None):
            raise ValueError("Only granted admission has a lease")
        return self


class AdmissionPort(Protocol):
    """Phase 1 defines the port; no in-process semaphore pretends to be global quota."""

    def request(self, request: AdmissionRequest) -> AdmissionDecision: ...
    def release(self, lease_id: str) -> None: ...
    def status(self, task_id: str) -> AdmissionDecision: ...


class RuntimeLease(Contract):
    """Phase-2 supervisor must verify identity before acquiring or recovering this lease."""

    lease_id: Name
    data_batch_id: Name
    generation: int = Field(gt=0)
    pid: int = Field(gt=0)
    process_identity: str = Field(min_length=1)
    startup_digest: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    workspace: Name
    collections: dict[
        Name,
        Annotated[
            str,
            Field(
                min_length=1, max_length=255, pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$"
            ),
        ],
    ]


class RuntimePort(Protocol):
    def inspect(self, data_batch_id: str) -> RuntimeLease | None: ...
