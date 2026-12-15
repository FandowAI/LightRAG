import json
from unittest.mock import AsyncMock

import pytest

from lightrag.conflict_governance.topic_writer import (
    generate_topic_report,
    validate_topic_report,
)
from lightrag.utils import TruncatedResponse

pytestmark = pytest.mark.offline


@pytest.fixture(autouse=True)
def reviewed_mode(monkeypatch):
    # The original review, search and adjudication protocol remains available.
    monkeypatch.setenv("KNOWLEDGE_REWRITE_REVIEW", "true")


@pytest.fixture
def members():
    return [
        {
            "id": 5,
            "quote": "复盘会上提到，早先曾有人提议自选。",
            "file_path": "复盘.md",
        },
        {"id": 7, "quote": "本期仅销售一部可试行。", "file_path": "试点通知.md"},
    ]


def draft():
    return {
        "sentences": [{"text": "复盘提到早先有人提议自选。", "evidence_ids": [5]}],
        "current": [],
        "gaps": [],
    }


def critic(**changes):
    return {
        "critique": ["5 是追述；7 的授权只限本期销售一部。"],
        "current_basis": [{"id": 7, "quote": "仅销售一部可试行"}],
        "search_queries": ["自选试点终止通知"],
        **changes,
    }


def brief(**changes):
    return {
        **draft(),
        "sentences": [
            *draft()["sentences"],
            {"text": "一份通知将试点限定在销售一部。", "evidence_ids": [7]},
        ],
        "focus": {
            "question": "自选方案是否已经获得全面批准？",
            "kind": "证据不足",
            "positions": [
                {
                    "label": "试点通知",
                    "text": "本期仅销售一部可试行。",
                    "evidence_ids": [7],
                }
            ],
        },
        **changes,
    }


def as_json(*args):
    return [json.dumps(a, ensure_ascii=False) for a in args]


@pytest.mark.asyncio
async def test_repair_only_uncovered_evidence(monkeypatch, members):
    monkeypatch.setenv("KNOWLEDGE_REWRITE_REVIEW", "false")
    partial = brief(**draft(), review_needed=False, unverified_pairs=[])
    patch = {"sentences": [brief()["sentences"][1]]}
    complete = AsyncMock(side_effect=as_json(partial, patch))
    complete.repair_incomplete = True
    result = await generate_topic_report("试点", members, complete)
    assert result["sentences"] == brief()["sentences"]
    followup = complete.await_args.args[0]
    assert members[1]["quote"] in followup and members[0]["quote"] not in followup


@pytest.mark.asyncio
async def test_writer_receives_document_meeting_identity_and_time(monkeypatch):
    monkeypatch.delenv("KNOWLEDGE_REWRITE_REVIEW")
    member = {
        "id": 5,
        "quote": "会议讨论人员培养。",
        "file_path": "0058_193次管理研讨会精彩言论（PPT-187次）.md",
        "source_document_context": (
            "# 193次管理研讨会精彩言论（PPT-187次）\n"
            "## 会议基本信息\n2020年召开第193次管理研讨会，会议材料为第187次PPT。"
        ),
    }
    result = brief(
        review_needed=False,
        unverified_pairs=[],
        sentences=[
            {"text": "2020年第193次管理研讨会讨论人员培养。", "evidence_ids": [5]}
        ],
        focus={
            "question": "会议如何讨论人员培养？",
            "kind": "互补说明",
            "positions": [
                {"label": "第193次会议", "text": "讨论人员培养。", "evidence_ids": [5]}
            ],
        },
    )
    complete = AsyncMock(return_value=as_json(result)[0])
    await generate_topic_report("人员培养", [member], complete)
    prompt = complete.await_args.args[0]
    assert "2020年召开第193次管理研讨会" in prompt
    assert "会议材料" in prompt
    assert "优先" in prompt and "会议名称" in prompt


def test_document_intro_keeps_meeting_identity_without_inventing_time():
    from lightrag.conflict_governance.topic_writer import document_intro

    content = (
        "{{LRdoc}}# 193次管理研讨会（PPT-187次）\n\n"
        "## 会议基本信息\n本次会议为2020年第193次研讨会，材料为第187次PPT。\n\n"
        "## 讨论\n人员培养。"
    )
    intro = document_intro(content)
    assert "2020年第193次研讨会" in intro
    assert "第187次PPT" in intro
    assert "## 讨论" not in intro
    assert document_intro("{{LRdoc}}# 培训资料\n\n## 正文\n内容。") == "# 培训资料"


@pytest.mark.asyncio
async def test_default_single_pass_keeps_both_accounts_pending(monkeypatch, members):
    monkeypatch.delenv("KNOWLEDGE_REWRITE_REVIEW")
    text = brief(review_needed=False, unverified_pairs=[[5, 7]])
    complete = AsyncMock(side_effect=as_json(text))
    report = await generate_topic_report("自选", members, complete)
    complete.assert_awaited_once()
    assert report["sentences"] == text["sentences"]
    assert report["critique"] == report["verifications"] == []
    assert report["unverified_pairs"] == [[5, 7]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first, message, count",
    [
        (
            brief(
                review_needed=False,
                unverified_pairs=[],
                sentences=[{"text": "一份通知提及试点。", "evidence_ids": [7]}],
            ),
            "遗漏",
            2,
        ),
        (
            brief(
                review_needed=False,
                unverified_pairs=[],
                sentences=[{"text": "后来一次会议决定自选。", "evidence_ids": [7, 5]}],
            ),
            "先后",
            2,
        ),
        (brief(review_needed=False, unverified_pairs=[[5, 999]]), "registered", 1),
    ],
)
async def test_direct_mode_still_checks_evidence(
    monkeypatch, members, first, message, count
):
    monkeypatch.delenv("KNOWLEDGE_REWRITE_REVIEW")
    members[0]["quote"] = "有人提议自选。"
    complete = AsyncMock(return_value=as_json(first)[0])
    with pytest.raises(ValueError, match=message):
        await generate_topic_report("自选", members, complete)
    assert complete.await_count == count


@pytest.mark.asyncio
@pytest.mark.parametrize("requests_review", [True, False])
async def test_single_pass_escalates_authority_or_search(
    monkeypatch, members, requests_review
):
    monkeypatch.delenv("KNOWLEDGE_REWRITE_REVIEW")
    current = (
        [] if requests_review else [{"text": "本期销售试点。", "evidence_ids": [7]}]
    )
    initial = brief(
        current=current, review_needed=requests_review, unverified_pairs=[[5, 7]]
    )
    complete = AsyncMock(side_effect=as_json(initial, critic(), brief(current=current)))
    search = AsyncMock(return_value=[])
    result = await generate_topic_report("自选", members, complete, search)
    assert complete.await_count == 3
    search.assert_awaited_once()
    assert result["current"] == current
    assert result["unverified_pairs"] == [[5, 7]]


@pytest.mark.asyncio
async def test_editor_receives_objection_and_split_evidence_without_using_external_hits(
    members,
):
    line = {"text": "试点范围仅含销售一部。", "evidence_ids": [7]}
    final = brief(current=[line])
    complete = AsyncMock(side_effect=as_json(draft(), critic(), final))
    search = AsyncMock(
        return_value=[
            members[1],
            {"id": 15, "file_path": "其他通知.md", "quote": "私人笔记内容"},
        ]
    )

    result = await generate_topic_report("自选", members, complete, search)
    prompts = [call.args[0] for call in complete.await_args_list]
    assert len(prompts) == 3
    assert draft()["sentences"][0]["text"] in prompts[1]
    assert critic()["critique"][0] in prompts[2]
    assert "其他通知.md" in prompts[2]
    assert "私人笔记内容" not in prompts[2]
    search.assert_awaited_once_with("自选试点终止通知")
    assert result["current"] == [line]
    assert result["focus"] == brief()["focus"]
    assert result["critique"] == critic()["critique"]
    assert any("其他通知.md" in text for text in result["gaps"])


@pytest.mark.asyncio
async def test_without_approved_current_policy_remains_history(members):
    complete = AsyncMock(
        side_effect=as_json(draft(), critic(current_basis=[]), brief())
    )
    report = await generate_topic_report("自选", members, complete)
    assert report["current"] == []
    assert "自选试点终止通知" in report["gaps"][0]


@pytest.mark.asyncio
async def test_editor_cannot_turn_unverified_proposal_into_current_policy(members):
    final = {**draft(), "current": draft()["sentences"]}
    complete = AsyncMock(side_effect=as_json(draft(), critic(current_basis=[]), final))
    with pytest.raises(ValueError, match="authority"):
        await generate_topic_report("自选", members, complete)


@pytest.mark.asyncio
async def test_rejects_fabricated_authority_quote(members):
    complete = AsyncMock(
        side_effect=as_json(
            draft(), critic(current_basis=[{"id": 7, "quote": "全员实行"}])
        )
    )
    with pytest.raises(ValueError, match="quote"):
        await generate_topic_report("自选", members, complete)
    assert complete.await_count == 2


@pytest.mark.asyncio
async def test_rejects_unregistered_source_even_when_found_in_search(members):
    final = {**draft(), "sentences": [{"text": "已推广", "evidence_ids": [20]}]}
    complete = AsyncMock(side_effect=as_json(draft(), critic(), final))
    with pytest.raises(ValueError, match="unregistered"):
        await generate_topic_report(
            "自选",
            members,
            complete,
            AsyncMock(return_value=[{"id": 20, "file_path": "补充.md"}]),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad", ["non-json", "[]", TruncatedResponse(json.dumps(draft()))]
)
async def test_invalid_model_output_is_retryable(members, bad):
    complete = AsyncMock(return_value=bad)
    with pytest.raises(ValueError):
        await generate_topic_report("自选", members, complete)
    assert complete.await_count == 1


@pytest.mark.parametrize("invalid", [[], [True], ["5"], [15]])
def test_manual_text_must_cite_selected_sources(members, invalid):
    report = {**draft(), "critique": []}
    report["sentences"][0]["evidence_ids"] = invalid
    with pytest.raises(ValueError, match="unregistered"):
        validate_topic_report(report, members)


def test_older_report_keeps_its_original_fields_and_text(members):
    legacy = {**draft(), "critique": []}
    legacy["sentences"][0]["text"] *= 30
    assert validate_topic_report(legacy, members) == legacy


@pytest.mark.parametrize("kind", ["证据不足", "互补说明"])
def test_one_supported_reading_needs_no_manufactured_opponent(members, kind):
    value = brief()
    value["focus"]["kind"] = kind
    assert (
        len(
            validate_topic_report({**value, "critique": []}, members)["focus"][
                "positions"
            ]
        )
        == 1
    )


def test_conflict_requires_two_supported_positions(members):
    value = brief()
    value["focus"]["kind"] = "观点分歧"
    with pytest.raises(ValueError, match="至少两条"):
        validate_topic_report({**value, "critique": []}, members)
    value["focus"]["positions"].append(
        {"label": "发言", "text": "另一说法。", "evidence_ids": [20]}
    )
    with pytest.raises(ValueError, match="unregistered"):
        validate_topic_report({**value, "critique": []}, members)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid",
    [
        draft(),
        brief(sentences=[{"text": "未见最终决议。", "evidence_ids": [5]}]),
    ],
)
async def test_long_or_unfocused_brief_is_rewritten_instead_of_clipped(
    members, invalid
):
    complete = AsyncMock(side_effect=as_json(draft(), critic(), invalid, brief()))
    report = await generate_topic_report("自选", members, complete)
    assert report["sentences"] == brief()["sentences"]
    assert complete.await_count == 4
    assert "返修要求" in complete.await_args.args[0]


@pytest.mark.asyncio
async def test_rewrite_budget_is_one_and_never_saves_a_truncated_report(members):
    invalid = brief(sentences=[{"text": "未形成最终决定。", "evidence_ids": [5]}])
    complete = AsyncMock(side_effect=as_json(draft(), critic(), invalid, invalid))
    with pytest.raises(ValueError, match="正文只写"):
        await generate_topic_report("自选", members, complete)
    assert complete.await_count == 4


@pytest.mark.asyncio
async def test_long_history_has_no_four_sentence_or_280_character_limit(members):
    final = brief(
        sentences=[
            {"text": "会议提议依据个人意愿选择长短期激励。" * 6, "evidence_ids": [5, 7]}
        ]
        * 6
    )
    complete = AsyncMock(side_effect=as_json(draft(), critic(), final))
    result = await generate_topic_report("自选", members, complete)
    assert result["sentences"] == final["sentences"]


@pytest.mark.asyncio
async def test_large_topic_uses_packets_and_one_complete_paragraph(
    monkeypatch, members
):
    monkeypatch.setattr("lightrag.conflict_governance.topic_writer._PACKET_MEMBERS", 1)

    def record(key):
        value = brief()
        value["sentences"] = [{"text": "一次会议讨论了自选。", "evidence_ids": [key]}]
        value["focus"]["positions"][0]["evidence_ids"] = [key]
        return value

    replies = []
    for member in sorted(members, key=lambda m: m["file_path"]):
        row = record(member["id"])
        replies.extend((row, critic(current_basis=[], search_queries=[]), row))
    replies.append(
        {
            "sentences": [
                {
                    "text": "两份材料均讨论自选，试点通知只涉及销售一部。",
                    "evidence_ids": [5, 7],
                }
            ],
            "check_groups": [],
        }
    )
    complete = AsyncMock(side_effect=as_json(*replies))
    result = await generate_topic_report("员工自选", members, complete)
    assert result["sentences"] == replies[-1]["sentences"]
    assert complete.await_count == 7


@pytest.mark.asyncio
@pytest.mark.parametrize("filename", ["", "第66次管理研讨会.md"])
async def test_undated_accounts_downgrade_a_real_unattributed_signed_decision(filename):
    samples = [
        {"id": 1, "quote": "会上就激励期限提出由公司定。"},
        {"id": 2, "quote": "会上就激励期限提出允许自选。"},
        {"id": 3, "quote": "会上签发正式决议，激励期限由公司定。"},
    ]
    for sample in samples:
        sample["file_path"] = filename
    line = {
        "text": "一份记载由公司定，另一份记载员工自选。另有一份签发的决议写明由公司定。",
        "evidence_ids": [1, 2, 3],
    }
    final = brief(sentences=[line])
    final["focus"]["positions"][0]["evidence_ids"] = [1]
    proposal = {
        "accounts": [
            {"id": 1, "anchor": "会上", "agenda": "激励期限"},
            {"id": 2, "anchor": "会上", "agenda": "激励期限"},
        ],
        "authority_id": 3,
        "kind": "signed_resolution",
        "anchor": "会上",
        "agenda": "激励期限",
        "quote": "激励期限由公司定",
    }
    complete = AsyncMock(
        side_effect=as_json(
            {**draft(), "sentences": [line]},
            critic(current_basis=[], verifications=[proposal]),
            final,
        )
    )
    result = await generate_topic_report("谁定激励期限", samples, complete)
    assert result["unverified_pairs"] == [[1, 2]] and result["verifications"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "permitted"),
    [
        ("另一份材料提出员工自选。", False),
        ("会议说明上次已决定由公司安排，这次改为员工自选。", True),
    ],
)
async def test_chronology_requires_original_sequence_cue(source, permitted):
    members = [
        {"id": 5, "quote": "一份材料提到由公司安排。"},
        {"id": 7, "quote": source},
    ]
    line = {"text": "后来一次会议提出由员工自选。", "evidence_ids": [7]}
    final = brief(
        sentences=[{"text": "有一次会议提到由公司安排。", "evidence_ids": [5]}, line]
    )
    calls = as_json(draft(), critic(current_basis=[]), final, final)
    complete = AsyncMock(side_effect=calls)
    if permitted:
        assert (await generate_topic_report("激励", members, complete))["sentences"][
            -1
        ] == line
    else:
        with pytest.raises(ValueError, match="先后"):
            await generate_topic_report("激励", members, complete)


@pytest.mark.asyncio
async def test_writer_repairs_omitted_competing_amount_even_when_both_ids_cited(
    monkeypatch,
):
    monkeypatch.delenv("KNOWLEDGE_REWRITE_REVIEW")
    sources = [
        {
            "id": i,
            "subject": "材料预算",
            "predicate": "单次上限",
            "value": value,
            "quote": f"纪要记载材料预算的单次上限为{value}。",
        }
        for i, value in [(5, "500元"), (7, "1,500元")]
    ]
    bad = brief(
        review_needed=False,
        unverified_pairs=[],
        sentences=[{"text": "会议规定上限为1500元。", "evidence_ids": [5, 7]}],
    )
    good = {
        **bad,
        "sentences": [
            {"text": "一份纪要记为500元，另一份记为1500元。", "evidence_ids": [5, 7]}
        ],
    }
    model = AsyncMock(side_effect=as_json(bad, good))
    result = await generate_topic_report("单次上限是多少？", sources, model)
    assert result["sentences"] == good["sentences"]
    assert "500元" in model.await_args_list[1].args[0]


@pytest.mark.asyncio
async def test_unresolved_opposite_accounts_cannot_share_only_one_claim(monkeypatch):
    monkeypatch.delenv("KNOWLEDGE_REWRITE_REVIEW")
    sources = [
        {"id": i, "value": value, "quote": f"纪要记载{value}自选期限。"}
        for i, value in [(5, "允许"), (7, "不允许")]
    ]
    bad = brief(
        review_needed=False,
        unverified_pairs=[[5, 7]],
        sentences=[{"text": "该会议不允许自选期限。", "evidence_ids": [5, 7]}],
    )
    good = {
        **bad,
        "unverified_pairs": [],
        "sentences": [
            {"text": "一份纪要记为可以自选期限。", "evidence_ids": [5]},
            {"text": "另一份纪要记为不能自选期限。", "evidence_ids": [7]},
        ],
    }
    model = AsyncMock(side_effect=as_json(bad, good))
    result = await generate_topic_report("可以自选期限吗？", sources, model)
    assert model.await_count == 2
    assert result["unverified_pairs"] == [[5, 7]]
    assert result["sentences"] == good["sentences"]
