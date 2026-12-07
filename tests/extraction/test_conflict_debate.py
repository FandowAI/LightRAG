"""Behavior of case-scoped deliberation with a scripted LLM."""

import json
from unittest.mock import AsyncMock

import pytest

from lightrag.conflict_governance.debate import run_debate
from lightrag.utils import TruncatedResponse

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


@pytest.fixture
def case():
    return {
        "left": {"id": 17, "quote": "员工每晚上限500元。", "file_path": "制度甲.md"},
        "right": {"id": 35, "quote": "主管每晚上限650元。", "file_path": "制度乙.md"},
        "decision": {"rationale": "Private reviewer note."},
    }


def opening(argument="scope analysis"):
    return json.dumps({"argument": argument, "evidence_ids": [17, 35]})


def verdict(**changes):
    return json.dumps(
        {
            "recommendation": "defer",
            "rationale": "Need to determine whether one policy replaces the other.",
            "missing_evidence": "Effective dates and definitions.",
            "rewrite": "两份材料分别记录了员工与主管的差旅上限，适用日期尚待确认。",
            "rewrite_title": "员工与主管的差旅上限有何不同？",
            "evidence_ids": [35, 17],
            **changes,
        }
    )


async def test_consults_independently_then_exchanges_and_summarizes(case):
    complete = AsyncMock(
        side_effect=[
            opening("opening A"),
            "```json\n" + opening("opening B") + "\n```",
            opening("objection from A"),
            opening("objection from B"),
            verdict(),
        ]
    )
    report = await run_debate(case, complete)
    prompts = [call.args[0] for call in complete.await_args_list]
    assert len(prompts) == 5
    assert prompts[0] != prompts[1]
    assert all("opening A" not in p and "opening B" not in p for p in prompts[:2])
    assert all("opening A" in p and "opening B" in p for p in prompts[2:])
    assert all(
        "objection from A" not in p and "objection from B" not in p for p in prompts[:4]
    )
    assert "objection from A" in prompts[-1] and "objection from B" in prompts[-1]
    assert all("Private reviewer note" not in p for p in prompts)
    assert report["recommendation"] == "defer"
    assert report["missing_evidence"]
    assert report["rewrite"] and report["rewrite_title"]
    assert len({r["role"] for r in report["rounds"]}) == 5
    assert all(set(r["evidence_ids"]) == {17, 35} for r in report["rounds"])
    assert "rounds" not in case


@pytest.mark.parametrize(
    "action", ["keep_both", "merge", "choose_left", "choose_right"]
)
async def test_can_suggest_resolution_without_changing_case(case, action):
    complete = AsyncMock(
        side_effect=[opening()] * 4
        + [verdict(recommendation=action, missing_evidence="")]
    )
    assert (await run_debate(case, complete))["recommendation"] == action
    assert case["decision"] == {"rationale": "Private reviewer note."}


@pytest.mark.parametrize(
    "bad",
    [
        "list",
        "[]",
        "x" * 33000,
        TruncatedResponse(opening()),
        json.dumps({"argument": "unknown source", "evidence_ids": [777]}),
        json.dumps({"argument": "bad type", "evidence_ids": ["17"]}),
        json.dumps({"argument": "", "evidence_ids": [17]}),
        json.dumps({"argument": "x" * 4097, "evidence_ids": [17]}),
    ],
    ids=[
        "invalid_json",
        "not_object",
        "oversized_response",
        "truncated",
        "invented_id",
        "invalid_id_type",
        "empty_argument",
        "oversized_argument",
    ],
)
async def test_invalid_round_stops_before_cross_examination(case, bad):
    complete = AsyncMock(side_effect=[bad, opening()])
    with pytest.raises(ValueError):
        await run_debate(case, complete)
    assert complete.await_count == 2


@pytest.mark.parametrize(
    "bad",
    [
        verdict(evidence_ids=[17]),
        verdict(recommendation="publish"),
        verdict(missing_evidence=" "),
        verdict(recommendation="choose_left"),
        verdict(rewrite=" "),
    ],
    ids=[
        "missing_side",
        "invalid_action",
        "missing_gap",
        "unresolved_gap",
        "empty_rewrite",
    ],
)
async def test_moderator_must_reconcile_evidence_before_suggesting_a_decision(
    case, bad
):
    complete = AsyncMock(side_effect=[opening()] * 4 + [bad])
    with pytest.raises(ValueError):
        await run_debate(case, complete)


async def test_missing_source_quote_short_circuits_before_model_call(case):
    complete = AsyncMock()
    case["left"]["quote"] = ""
    with pytest.raises(ValueError, match="quote"):
        await run_debate(case, complete)
    complete.assert_not_awaited()


async def test_debate_receives_verified_source_context(case):
    case["left"]["source_context"] = {
        "heading": "洗护组工作汇报",
        "excerpt": "洗护组请假3人。",
        "file_path": "制度甲.md",
    }
    complete = AsyncMock(side_effect=[opening()] * 4 + [verdict()])
    result = await run_debate(case, complete)
    assert all("洗护组工作汇报" in call.args[0] for call in complete.await_args_list)
    assert result["source_context"]["left"]["heading"] == "洗护组工作汇报"


async def test_context_finds_preceding_heading_across_chunk_boundary():
    from lightrag.conflict_governance.debate import source_context

    document = "# 10月月会\n## 护肤组\n请假5人。\n## 洗护组\n第一段。\n请假3人。"
    claim = {"quote": "请假3人。", "file_path": "会议.md"}
    context = source_context(claim, document)
    assert context["heading"] == "洗护组"
    assert "请假3人。" in context["excerpt"]
    assert context["file_path"] == "会议.md"


async def test_context_refuses_ambiguous_quote():
    from lightrag.conflict_governance.debate import source_context

    assert (
        source_context(
            {"quote": "请假3人。", "file_path": "会议.md"},
            "# A\n请假3人。\n# B\n请假3人。",
        )
        is None
    )


async def test_context_based_keep_both_requires_both_heading_evidence(case):
    case["left"]["source_context"] = {
        "heading": "洗护组",
        "excerpt": "洗护组请假3人。",
        "file_path": "制度甲.md",
    }
    case["right"]["source_context"] = {
        "heading": "护肤组",
        "excerpt": "护肤组请假5人。",
        "file_path": "制度乙.md",
    }
    complete = AsyncMock(
        side_effect=[opening()] * 4
        + [
            verdict(
                recommendation="keep_both",
                missing_evidence="",
                rationale="两条可以并存。",
            )
        ]
    )
    result = await run_debate(case, complete)
    assert result["recommendation"] == "defer"


async def test_missing_source_context_cannot_be_auto_accepted(case):
    case["_context_checked"] = True
    complete = AsyncMock(
        side_effect=[opening()] * 4
        + [verdict(recommendation="keep_both", missing_evidence="", rationale="并存。")]
    )
    result = await run_debate(case, complete)
    assert result["recommendation"] == "defer"
