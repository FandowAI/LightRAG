"""Priority and per-claim coverage for historical issue comparisons."""

import pytest

from lightrag.conflict_governance.discovery_selection import select_discovery_candidates

pytestmark = pytest.mark.offline


def evidence(claim_id, subject, predicate, quote):
    return {
        "id": claim_id,
        "claim_id": claim_id,
        "subject": subject,
        "predicate": predicate,
        "quote": quote,
    }


def test_distinct_new_questions_get_a_comparison_before_one_gets_a_second():
    quotes = [
        "CR-88 的储藏温度必须低于七度。",
        "供应链要求 CR-88 改为五度储藏。",
        "仓库开始在冷链柜执行 CR-88。",
        "票务中心按 RY-19 发放补乘凭证。",
    ]
    candidates = [
        {
            "id": issue,
            "examples": [evidence(20 + issue, "历史部门", "办理事项", quote)],
        }
        for issue, quote in enumerate(quotes, start=1)
    ]
    cold = evidence(17, "采购部", "冷藏温度", "采购部提出 CR-88 的温控仍需调整。")
    ticket = evidence(18, "客运处", "补票手续", "客运处撤回 RY-19。")
    rows = [cold, ticket]
    signals = {c["id"]: {"cosine": 0.1} for c in candidates}

    selection = select_discovery_candidates(rows, candidates, signals, limit=2)
    selected, by_claim = selection
    assert len(selected) == 2
    (cold_id,) = by_claim[cold["id"]]
    assert cold_id in {1, 2, 3}
    assert by_claim[ticket["id"]] == [4]
    assert {c["id"] for c in selected} == {cold_id, 4}
    assert select_discovery_candidates(rows, candidates, signals, limit=2) == selection


def test_same_motion_keeps_distinct_approval_and_rejection_source_quotes():
    new = evidence(9, "管理部", "庭审录音保留", "管理部重新审议 TR-77。")
    old = [
        evidence(1, "理事会", "签批", "理事会批准 TR-77，保存庭审录音。"),
        evidence(2, "执行办", "存档", "TR-77 已获批准，开始保存庭审录音。"),
        evidence(3, "评审组", "复核", "评审组否决 TR-77，要求封存庭审录音。"),
    ]
    (issue,), by_claim = select_discovery_candidates(
        [new], [{"id": 5, "examples": old}], {}, limit=1
    )
    assert by_claim == {9: [5]}
    shown = {row["quote"] for row in issue["examples"]}
    assert old[2]["quote"] in shown
    assert shown & {old[0]["quote"], old[1]["quote"]}
    assert len(shown) == 2


@pytest.mark.parametrize(
    ("first_subject", "second_subject", "field", "current", "prior"),
    [
        (
            "行政部",
            "市场部",
            "工作安排",
            "行政部在会上讨论了本次工作安排，确认档案归柜。",
            "市场部在会上讨论了本次工作安排，确认海报印刷。",
        ),
        (
            "采购部",
            "采购部",
            "讨论意见",
            "采购部在本次会议讨论意见时提出必须更换货梯钢索。",
            "采购部在本次会议讨论意见时提出准备订购冬装。",
        ),
    ],
)
def test_meeting_template_with_different_matters_does_not_consume_a_slot(
    first_subject, second_subject, field, current, prior
):
    new = evidence(9, first_subject, field, current)
    history = [{"id": 5, "examples": [evidence(1, second_subject, field, prior)]}]
    selected, by_claim = select_discovery_candidates([new], history, {})
    assert selected == []
    assert by_claim == {9: []}
