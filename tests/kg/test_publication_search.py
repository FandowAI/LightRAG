import pytest

from lightrag.conflict_governance.publication_search import search_publications
from lightrag.conflict_governance.store import GovernanceStore


pytestmark = pytest.mark.offline


def test_searches_only_approved_history_text_in_callers_snapshot(tmp_path):
    store = GovernanceStore(tmp_path / "history.sqlite")
    source = "会上讨论了两个不同的激励方案。"
    store.enqueue("old", "meeting.md", {"chunk-1": source})
    store.finish(
        store.take_job(),
        [
            {
                "subject": "会议",
                "predicate": "主题",
                "value": "激励",
                "quote": source,
            }
        ],
    )
    claim_id = store.effective_claims()[0]["id"]
    topic = store.create_topic("激励改革讨论")
    topic = store.set_topic_members(topic["id"], [claim_id], topic["revision"])
    report = {
        "sentences": [
            {"text": "两种方案并行的讨论期称作双轨让渡期。", "evidence_ids": [claim_id]}
        ],
        "current": [{"text": "单独待核的现行口径。", "evidence_ids": [claim_id]}],
        "gaps": ["查找外地分公司签批单"],
        "critique": [],
    }
    topic = store.save_topic_draft(topic["id"], topic["revision"], report)
    with store._db() as db:
        db.execute("BEGIN")
        assert search_publications(db, "什么是双轨让渡期？", 10) == []
        store.publish_topic(topic["id"], topic["revision"], report, "reviewer", False)
        assert search_publications(db, "激励改革讨论", 10) == []
    with store._db() as db:
        db.execute("BEGIN")
        result = search_publications(db, "双轨让渡期是什么意思？", 10)
        assert [r["content"] for r in result] == [report["sentences"][0]["text"]]
        assert search_publications(db, "请问什么是双轨让渡期？", 10) == result
        assert search_publications(db, "请查一下激励改革讨论", 10) == result
        assert search_publications(db, "外地分公司签批单", 10) == []
        assert search_publications(db, "单独待核的现行口径", 10) == []
        assert search_publications(db, "员工用餐补贴多少？", 10) == []
        store.remove_document("old")
        assert search_publications(db, "双轨让渡期", 10) == result
    with store._db() as db:
        assert search_publications(db, "双轨让渡期", 10) == []
