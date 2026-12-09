import copy
import json
from unittest.mock import AsyncMock

import pytest

from lightrag.conflict_governance.incremental_writer import (
    PromptBudgetExceeded,
    budgeted_complete,
    fits_topic_report,
    update_topic_report,
)

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


class Tokenizer:
    def encode(self, text):
        return text.encode()


def member(key, text, **values):
    return {"id": key, "quote": text, **values}


def line(text, *ids):
    return {"text": text, "evidence_ids": list(ids)}


def report(lines):
    return {
        "sentences": lines,
        "current": [],
        "critique": [],
        "gaps": [],
        "unverified_pairs": [],
        "verifications": [],
        "focus": {
            "kind": "互补说明",
            "question": "试点如何实施？",
            "positions": [{"label": "会议记录", **lines[0]}],
        },
    }


def align(kind, old, new, wording=None, handle=0):
    return {
        "links": [
            {
                "kind": kind,
                "new_line": 0,
                "handle": handle,
                "old": {"id": old["id"], "quote": old["quote"]},
                "new": {"id": new["id"], "quote": new["quote"]},
                "wording": wording,
            }
        ]
    }


class Editor:
    def __init__(self, alignment=None):
        self.prompts = []
        self.alignment = alignment

    async def __call__(self, prompt):
        self.prompts.append(prompt)
        packet = json.loads(prompt.splitlines()[-1])
        if "old_lines" in packet:
            result = self.alignment or {
                "links": [
                    {"kind": "independent", "new_line": i}
                    for i in range(len(packet["new_lines"]))
                ]
            }
        else:
            result = dict(
                report([line(row["quote"], row["id"]) for row in packet["members"]]),
                review_needed=False,
            )
        return json.dumps(result, ensure_ascii=False)


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_REWRITE_REVIEW", "false")


async def update(base, new, edit, read, **opts):
    return await update_topic_report(
        "试点",
        base,
        new,
        edit,
        tokenizer=Tokenizer(),
        read_old=read,
        input_tokens=opts.pop("input_tokens", 32_000),
        **opts,
    )


async def test_large_baseline_is_edited_by_handle_with_all_citations():
    a = member(1, "甲会建议先试行。")
    b = member(10001, "乙会建议先试行。")
    prior = report([line(a["quote"], *range(1, 10001))])
    original = copy.deepcopy(prior)
    wording = "甲会和乙会均建议先试行。"
    edit = Editor(align("same", a, b, wording))
    read = AsyncMock(return_value=[a])
    result = await update(prior, [b], edit, read)
    assert result["sentences"] == [line(wording, *range(1, 10002))]
    assert prior == original
    assert "9999" not in "".join(edit.prompts)
    read.assert_awaited_once_with([1])


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("销售一部希望按月执行。", "销售二部希望按月执行。"),
        ("允许全体员工参加。", "不允许全体员工参加。"),
        ("外地员工也可参加。", "仅限本地员工参加。"),
    ],
)
async def test_wrong_same_or_unsafe_wording_keeps_both_versions(left, right):
    a, b = member(1, left), member(2, right)
    edit = Editor(align("same", a, b, "公司已全面批准。"))
    result = await update(
        report([line(left, 1)]), [b], edit, AsyncMock(return_value=[a])
    )
    assert result["sentences"] == [line(left, 1), line(right, 2)]


async def test_late_import_with_earlier_meeting_date_comes_first():
    a = member(1, "2024年的例会建议拟定预算。")
    b = member(2, "2021年的例会建议先行调研。")
    base = report([line(a["quote"], 1)])
    edit = Editor(align("related", a, b))
    result = await update(base, [b], edit, AsyncMock(return_value=[a]))
    assert result["sentences"] == [line(b["quote"], 2), line(a["quote"], 1)]


async def test_corroborating_one_clause_cannot_cite_it_for_the_whole_prior_history():
    a, b = member(1, "建议按月实施。"), member(3, "建议按月实施。")
    combined = line("一份纪要建议按月实施，另一份纪要反对执行。", 1, 2)
    result = await update(
        report([combined]),
        [b],
        Editor(align("same", a, b)),
        AsyncMock(return_value=[a]),
    )
    assert result["sentences"] == [combined, line(b["quote"], 3)]


async def test_opposition_keeps_old_findings_and_unrelated_current_policy():
    a = member(1, "研发会议同意试点。")
    b = member(2, "研发会议否决试点。")
    other = member(3, "费用政策全年适用。")
    prior = report([line(a["quote"], 1), line(other["quote"], 3)])
    prior["current"] = prior["sentences"].copy()
    prior["gaps"] = ["须查原始会议纪要"]
    edit = Editor(align("disputed", a, b))
    result = await update(prior, [b], edit, AsyncMock(return_value=[a, other]))
    assert result["current"] == [line(other["quote"], 3)]
    assert result["unverified_pairs"] == [[1, 2]]
    assert result["gaps"] == prior["gaps"]
    assert result["sentences"] == [
        line(a["quote"], 1),
        line(b["quote"], 2),
        line(other["quote"], 3),
    ]
    assert result["focus"]["kind"] == "观点分歧"


@pytest.mark.parametrize("bad", ["unknown_id", "invented_quote", "bogus_decision"])
async def test_alignment_rejects_unsubstantiated_edits_after_one_repair(bad):
    a, b = member(1, "原文甲。"), member(2, "原文乙。")
    raw = align("same", a, b)
    if bad == "unknown_id":
        raw["links"][0]["new"]["id"] = 77
    elif bad == "invented_quote":
        raw["links"][0]["old"]["quote"] = "并无此引文"
    else:
        raw["verifications"] = [{"authority_id": 1}]
    edit = Editor(raw)
    prior = report([line(a["quote"], 1)])
    with pytest.raises(ValueError):
        await update(prior, [b], edit, AsyncMock(return_value=[a]))
    assert len(edit.prompts) == 3
    assert "返修要求" in edit.prompts[-1]
    assert prior["sentences"] == [line(a["quote"], 1)]


async def test_unavailable_old_source_never_used_for_attribution():
    b = member(2, "新记录。")
    edit = Editor()
    with pytest.raises(ValueError):
        await update(
            report([line("旧记录。", 1)]), [b], edit, AsyncMock(return_value=[])
        )
    assert len(edit.prompts) == 1


async def test_cold_start_uses_private_previous_page_and_caps_original_inputs():
    new = [
        member(i, f"已记录样本{i}。", doc_id=str(i), chunk_id=str(i))
        for i in range(1, 10)
    ]
    edit = Editor()
    read = AsyncMock(
        side_effect=AssertionError("this page has all intermediate evidence")
    )
    result = await update(None, new, edit, read, max_blocks=3)
    assert result["sentences"] == [line(m["quote"], m["id"]) for m in new]
    assert all(
        len(json.loads(p.splitlines()[-1])["members"]) <= 3 for p in edit.prompts
    )
    assert any("old_lines" in p for p in edit.prompts)


async def test_wire_budget_includes_instructions_and_repair_and_deduplicates_meeting_context():
    marker = "文档标题与日期的唯一记录"
    rows = [member(i, f"原句{i}。", source_document_context=marker) for i in (1, 2)]
    edit = Editor()
    result = await update(None, rows, edit, AsyncMock())
    assert result["sentences"]
    assert edit.prompts[0].count(marker) == 1
    budget = len(Tokenizer().encode(edit.prompts[0]))
    assert fits_topic_report("试点", rows, tokenizer=Tokenizer(), input_tokens=budget)
    assert not fits_topic_report(
        "试点", rows, tokenizer=Tokenizer(), input_tokens=budget - 1
    )
    failed = AsyncMock(return_value="oops")
    with pytest.raises(PromptBudgetExceeded):
        await update(None, rows[:1], failed, AsyncMock(), input_tokens=10)
    failed.assert_not_awaited()
    single = Editor()
    await update(None, rows[:1], single, AsyncMock())
    single_budget = len(Tokenizer().encode(single.prompts[0]))
    with pytest.raises(PromptBudgetExceeded):
        await update(None, rows[:1], failed, AsyncMock(), input_tokens=single_budget)
    assert failed.await_count == 1
    assert len(Tokenizer().encode(failed.await_args.args[0])) <= single_budget


async def test_malformed_json_once_recovers_without_resending_large_response():
    row = member(1, "一次讨论建议先试行。")
    correct = dict(report([line(row["quote"], 1)]), review_needed=False)
    model = AsyncMock(side_effect=["not JSON", json.dumps(correct)])
    actual = await update(None, [row], model, AsyncMock())
    assert actual["sentences"] == correct["sentences"]
    assert "返修要求" in model.await_args.args[0]
    assert "not JSON" not in model.await_args.args[0]


async def test_editor_cannot_upgrade_proposal_to_formal_approval():
    new = member(1, "会议提出将方案报审，尚待批准。")
    wrong = dict(report([line("会议已正式批准方案。", 1)]), review_needed=False)
    model = AsyncMock(return_value=json.dumps(wrong))
    with pytest.raises(ValueError, match="获批"):
        await update(None, [new], model, AsyncMock())
    assert model.await_count == 2


async def test_existing_guard_reused_for_identical_tokenizer_and_reserve():
    tokenizer = Tokenizer()
    complete = budgeted_complete(AsyncMock(), tokenizer=tokenizer, input_tokens=50)
    assert budgeted_complete(complete, tokenizer=tokenizer, input_tokens=50) is complete


@pytest.mark.parametrize("trusted", [True, False])
async def test_later_signed_authority_can_resolve_only_the_original_meeting(trusted):
    meeting = "第66次管理研讨会"
    agenda = "激励期限"
    a = member(1, f"{meeting}讨论{agenda}，一份纪要称允许员工自选。")
    b = member(2, f"{meeting}讨论{agenda}，另一份纪要称由公司确定。")
    authority_meeting = meeting if trusted else "第68次管理研讨会"
    signed = member(3, f"{authority_meeting}正式签发决议，激励期限由公司确定。")
    base = report([line(a["quote"], 1), line(b["quote"], 2)])
    base["unverified_pairs"] = [[1, 2]]
    verification = {
        "kind": "signed_resolution",
        "accounts": [
            {"id": row["id"], "anchor": meeting, "agenda": agenda} for row in (a, b)
        ],
        "authority_id": 3,
        "anchor": authority_meeting,
        "agenda": agenda,
        "quote": "激励期限由公司确定",
    }
    direct_answer = dict(report([line(signed["quote"], 3)]), review_needed=False)
    model = AsyncMock(
        side_effect=[
            json.dumps(x, ensure_ascii=False)
            for x in (
                direct_answer,
                {"links": [{"kind": "independent", "new_line": 0}]},
                {"verifications": [verification]},
            )
        ]
    )
    result = await update(base, [signed], model, AsyncMock(return_value=[a, b]))
    assert result["unverified_pairs"] == ([] if trusted else [[1, 2]])
    assert result["verifications"] == ([verification] if trusted else [])
    assert result["current"] == []
    assert result["sentences"] == [line(m["quote"], m["id"]) for m in (a, b, signed)]
    assert "disputed_accounts" in model.await_args.args[0]
