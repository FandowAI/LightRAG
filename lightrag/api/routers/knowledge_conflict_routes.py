"""Operator endpoints for reviewing and resolving knowledge conflicts.

The governance store is synchronous. Every store call is therefore dispatched
through ``asyncio.to_thread`` so a database operation does not block the API
server's event loop. The router does not import or assume a particular store
implementation; ``LightRAG`` supplies the optional ``conflict_governance``
service at startup.
"""

import asyncio
import os
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

from lightrag.conflict_governance.cpt_export import cpt_status, export_cpt
from lightrag.utils import logger

from ..utils_api import get_combined_auth_dependency, internal_server_error
from .topic_history_routes import create_topic_history_routes

DecisionAction = Literal["choose_left", "choose_right", "keep_both", "merge", "defer"]


class WithdrawalConfirmation(BaseModel):
    actor: str = Field(min_length=1, max_length=256)
    rationale: str = Field(min_length=1, max_length=4096)


class IssueMembershipDecision(BaseModel):
    issue_id: int | None = Field(..., gt=0)


class KnowledgeConflictDecisionRequest(BaseModel):
    """An operator's declared decision on a conflict case.

    ``actor`` is an audit label supplied by the caller. It is deliberately not
    represented as, or derived from, the identity authenticated by the API.
    """

    action: DecisionAction
    rationale: str = Field(min_length=1, max_length=4096)
    actor: str = Field(min_length=1, max_length=256)
    merged_text: str | None = Field(default=None, max_length=8192)

    @field_validator("rationale", "actor")
    @classmethod
    def require_nonblank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


def create_knowledge_conflict_routes(rag, api_key=None):
    """Create authenticated routes around the optional governance store."""

    router = APIRouter(
        prefix="/knowledge-conflicts",
        tags=["knowledge-conflicts"],
        dependencies=[Depends(get_combined_auth_dependency(api_key))],
    )
    # The manager sets this in the isolated worker's startup environment. All
    # local document, issue and claim IDs in this snapshot share this scope.
    corpus_scope = {
        "data_batch_id": os.environ.get("LIGHTRAG_MANAGED_BATCH_ID") or None,
        "workspace": getattr(rag, "workspace", ""),
    }

    def get_store():
        service = getattr(rag, "conflict_governance", None)
        store = getattr(service, "store", None)
        if store is None:
            raise HTTPException(
                status_code=503,
                detail="Knowledge conflict governance is disabled.",
            )
        return store

    async def call_store(operation, method_name, *args, **kwargs):
        is_case_operation = method_name in {
            "get_case",
            "topics_for_case",
            "topic_from_case",
            "resolve",
            "confirm_survivor",
        }
        try:
            return await asyncio.to_thread(
                getattr(get_store(), method_name), *args, **kwargs
            )
        except HTTPException:
            raise
        except (KeyError, LookupError) as exc:
            if not is_case_operation:
                logger.error(f"Knowledge conflict {operation} failed: {exc}")
                raise internal_server_error(exc) from exc
            detail = (
                "Withdrawal review not found."
                if method_name == "confirm_survivor"
                else "Knowledge conflict case not found."
            )
            raise HTTPException(status_code=404, detail=detail) from exc
        except ValueError as exc:
            if not is_case_operation:
                logger.error(f"Knowledge conflict {operation} failed: {exc}")
                raise internal_server_error(exc) from exc
            # Only case-domain validation messages are safe to expose. Store
            # infrastructure exceptions still use the sanitized 500 response.
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.error(f"Knowledge conflict {operation} failed: {exc}")
            raise internal_server_error(exc) from exc

    @router.get("/status")
    async def status():
        counts = await call_store("status lookup", "status")
        state = getattr(rag.conflict_governance, "backfill_state", None)
        return {**counts, "backfill": state} if state is not None else counts

    @router.get("/cases")
    async def cases(
        status: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ):
        return await call_store(
            "case listing",
            "cases",
            status=status,
            limit=limit,
            offset=offset,
        )

    async def corpus_view(read_snapshot, **options):
        store = get_store()
        try:
            view = await asyncio.to_thread(read_snapshot, store, **options)
        except Exception as exc:
            logger.exception("Could not read the CPT corpus snapshot")
            raise internal_server_error(exc) from exc
        if read_snapshot is cpt_status:
            view = {"summary": view}
        else:
            # Qualify the provenance without changing the digest of the corpus.
            view["manifest"]["scope"] = corpus_scope
        return {
            **view,
            "scope": corpus_scope,
            "backfill": getattr(rag.conflict_governance, "backfill_state", None),
            "discovery": getattr(rag.conflict_governance, "issue_backfill_state", None),
        }

    @router.get("/cpt/status")
    async def corpus_status():
        """Return ledger coverage, including sources still awaiting processing."""
        return await corpus_view(cpt_status)

    @router.get("/issue-reviews")
    async def membership_reviews(
        limit: int = Query(default=20, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ):
        get_store()
        history = rag.conflict_governance.topic_history
        return await asyncio.to_thread(
            lambda: history.issues.membership_reviews(limit, offset)
        )

    @router.post("/issue-reviews/{review_id}/decision")
    async def decide_membership(review_id: int, request: IssueMembershipDecision):
        get_store()
        history = rag.conflict_governance.topic_history
        try:
            result = await asyncio.to_thread(
                lambda: history.issues.decide_membership(review_id, request.issue_id)
            )
        except KeyError as exc:
            raise HTTPException(
                status_code=404, detail="Issue review not found"
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        history.discovery_wake.set()
        return result

    @router.get("/cpt/export")
    async def corpus_export(
        layout: Literal[
            "paragraphs", "documents", "documents_all_sources"
        ] = "paragraphs",
    ):
        """Return one consistent corpus snapshot with its source manifest."""
        return await corpus_view(export_cpt, layout=layout)

    @router.get("/cases/{case_id}")
    async def get_case(case_id: str):
        case = await call_store("case lookup", "get_case", case_id)
        if case is None:
            raise HTTPException(
                status_code=404, detail="Knowledge conflict case not found."
            )
        return case

    @router.get("/cases/{case_id}/topics")
    async def related_topics(case_id: int):
        return await call_store("related topic lookup", "topics_for_case", case_id)

    @router.post("/cases/{case_id}/topic-from-case")
    async def topic_from_case(case_id: int):
        topic = await call_store("case topic creation", "topic_from_case", case_id)
        rag.conflict_governance.topic_history.wake.set()
        return topic

    @router.post("/cases/{case_id}/decision")
    async def decide_case(case_id: str, request: KnowledgeConflictDecisionRequest):
        return await call_store(
            "decision",
            "resolve",
            case_id,
            request.action,
            request.rationale,
            request.actor,
            request.merged_text,
        )

    async def case_debate(method_name, case_id):
        get_store()  # Return the same service-disabled response as the case routes.
        try:
            return await getattr(rag.conflict_governance, method_name)(case_id)
        except KeyError as exc:
            raise HTTPException(
                status_code=404, detail="Knowledge conflict case not found."
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=409, detail="This case is no longer open for debate."
            ) from exc

    @router.get("/cases/{case_id}/debate")
    async def get_case_debate(case_id: int):
        """Read the evidence review and recommendation, if available."""
        return await case_debate("get_debate", case_id)

    @router.post("/cases/{case_id}/debate")
    async def request_case_debate(case_id: int, refresh: bool = False):
        """Enqueue a review without changing the human decision."""
        if not refresh:
            return await case_debate("request_debate", case_id)
        get_store()
        try:
            return await rag.conflict_governance.request_debate(case_id, refresh=True)
        except KeyError as exc:
            raise HTTPException(404, "Knowledge conflict case not found.") from exc
        except ValueError as exc:
            raise HTTPException(409, "This case is no longer open for debate.") from exc

    @router.get("/effective-claims")
    async def effective_claims(
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ):
        return await call_store(
            "effective-claim listing",
            "effective_claims",
            limit=limit,
            offset=offset,
        )

    @router.get("/withdrawal-reviews")
    async def withdrawal_reviews(
        limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)
    ):
        return await call_store(
            "withdrawal review listing", "withdrawal_reviews", limit, offset
        )

    @router.post("/withdrawal-reviews/{review_id}/confirm")
    async def confirm_survivor(review_id: int, request: WithdrawalConfirmation):
        return await call_store(
            "source confirmation",
            "confirm_survivor",
            review_id,
            request.actor,
            request.rationale,
        )

    @router.post("/retry")
    async def retry_failed():
        return await call_store("failed-case retry", "retry_failed")

    router.include_router(create_topic_history_routes(rag))
    return router
