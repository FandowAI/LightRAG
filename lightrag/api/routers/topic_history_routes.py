"""Review and publish versioned histories for cross-document business issues."""

import asyncio
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from lightrag.conflict_governance.topic_service import publication_view
from lightrag.utils import logger


class NewTopic(BaseModel):
    title: str = Field(min_length=1, max_length=256)
    case_id: int | None = Field(default=None, gt=0)


class TopicSelection(BaseModel):
    revision: int = Field(ge=0)
    claim_ids: list[int]


class TopicPublication(BaseModel):
    revision: int = Field(ge=0)
    report: dict
    actor: str = Field(min_length=1, max_length=256)
    approve_current: bool = False


class TopicCorrection(BaseModel):
    action: Literal["move", "merge"]
    target_topic_id: int = Field(gt=0)
    source_revision: int = Field(ge=0)
    target_revision: int = Field(ge=0)
    claim_ids: list[int] = Field(default_factory=list)
    actor: str = Field(min_length=1, max_length=256)
    reason: str = Field(min_length=1, max_length=2000)


def create_topic_history_routes(rag):
    router = APIRouter(prefix="/topics")

    def service():
        svc = getattr(rag, "conflict_governance", None)
        if svc is None:
            raise HTTPException(503, "请先在此实例启用知识分歧治理。")
        return svc

    async def call(name, *args):
        try:
            return await asyncio.to_thread(getattr(service().store, name), *args)
        except KeyError as exc:
            raise HTTPException(404, "议题、案件或来源已不存在。") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.get("")
    async def list_topics():
        return await call("topics")

    @router.post("")
    async def create_topic(request: NewTopic):
        title = request.title.strip()
        if not title:
            raise HTTPException(422, "请填写具体议题。")
        topic = await call("create_topic", title, request.case_id)
        # A model search failure still leaves a usable topic and manual search.
        try:
            await service().topic_history.discover(topic)
        except Exception as exc:  # noqa: BLE001 - preserve a created topic for manual evidence selection
            logger.warning(
                "Initial evidence search for issue %s failed (%s)",
                topic["id"],
                type(exc).__name__,
            )
            detail = await call("topic", topic["id"])
            return {
                **detail,
                "discovery_warning": "自动选材未完成，可通过候选证据补入来源。",
            }
        service().topic_history.wake.set()
        return await call("topic", topic["id"])

    @router.get("/publications")
    async def publications(
        view: Literal["history", "current"] = "history",
        topic_id: int | None = None,
        limit: int = Query(50, ge=1, le=100),
        offset: int = Query(0, ge=0),
    ):
        """Return saved histories or human-approved current policy, with source locators."""
        rows = await call("topic_publications", limit, offset, topic_id)
        return [item for row in rows if (item := publication_view(row, view))]

    @router.get("/{topic_id}")
    async def get_topic(topic_id: int):
        return await call("topic", topic_id)

    @router.get("/{topic_id}/candidates")
    async def candidates(topic_id: int, q: str = Query(default="", max_length=512)):
        detail = await get_topic(topic_id)
        return await service().topic_history.candidates(topic_id, q, topic=detail)

    @router.put("/{topic_id}/members")
    async def select_members(topic_id: int, request: TopicSelection):
        result = await call(
            "set_topic_members", topic_id, request.claim_ids, request.revision
        )
        service().topic_history.wake.set()
        return result

    @router.post("/{topic_id}/correct-members")
    async def correct_topic(topic_id: int, request: TopicCorrection):
        from lightrag.conflict_governance.topic_corrections import correct_members

        history = service().topic_history

        def correct():
            return correct_members(
                history.issues,
                topic_id,
                request.target_topic_id,
                request.action,
                request.claim_ids,
                request.source_revision,
                request.target_revision,
                request.actor,
                request.reason,
            )

        try:
            result = await asyncio.to_thread(correct)
        except KeyError as exc:
            raise HTTPException(404, "议题或来源已不存在。") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        history.wake.set()
        return result

    @router.post("/{topic_id}/generate")
    async def generate(topic_id: int):
        result = await call("request_topic_generation", topic_id)
        service().topic_history.wake.set()
        return result

    @router.post("/{topic_id}/publish")
    async def publish(topic_id: int, request: TopicPublication):
        return await call(
            "publish_topic",
            topic_id,
            request.revision,
            request.report,
            request.actor,
            request.approve_current,
        )

    return router
