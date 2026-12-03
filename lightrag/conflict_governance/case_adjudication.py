"""Apply evidence-bound moderator findings to case decisions and searchable history."""

import json

from .topic_store import _LIMIT, _publish_saved_report

CASE_HISTORY_SCHEMA = """
CREATE TABLE IF NOT EXISTS case_history_groups(
    topic_id INTEGER PRIMARY KEY REFERENCES history_topics ON DELETE CASCADE,
    group_key TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS case_history_group_key ON case_history_groups(group_key);
"""

_ACTOR = "AI 辩论自动裁决"
_ACTIONS = {"choose_left", "choose_right", "keep_both", "merge", "defer"}


def _completed_feedback(result, pair):
    if not isinstance(result, dict) or not isinstance(result.get("rounds"), list):
        return False
    moderator = result["rounds"][-1] if result["rounds"] else {}
    if not isinstance(moderator, dict):
        return False
    cited = moderator.get("evidence_ids")
    action = result.get("recommendation")
    why = result.get("rationale")
    gap = result.get("missing_evidence")
    return (
        isinstance(action, str)
        and action in _ACTIONS
        and isinstance(why, str)
        and 0 < len(why.strip()) <= 4096
        and isinstance(gap, str)
        and len(gap) <= 4096
        and bool(gap.strip()) == (action == "defer")
        and isinstance(cited, list)
        and all(type(i) is int for i in cited)
        and set(cited) == set(pair)
    )


def _active_history_for_pair(db, pair):
    for row in db.execute(
        """SELECT t.title,p.revision,p.report FROM history_publications p
           JOIN history_topics t ON t.id=p.topic_id
           JOIN history_members l ON l.topic_id=t.id AND l.claim_id=? AND l.selected=1
           JOIN history_members r ON r.topic_id=t.id AND r.claim_id=? AND r.selected=1
           WHERE p.valid=1 ORDER BY p.created_at DESC""",
        pair,
    ):
        lines = json.loads(row["report"])["sentences"]
        if set(pair).issubset(i for line in lines for i in line["evidence_ids"]):
            return (
                row["title"],
                row["revision"],
                "".join(line["text"] for line in lines),
            )
    return None


class CaseAdjudicationMixin:
    def reconcile_debates(self, limit=50):
        """Recover a crash between debate completion and automatic adjudication."""
        with self._db() as db:
            completed = db.execute(
                """SELECT c.id,d.result FROM cases c JOIN case_debates d ON d.case_id=c.id
                   WHERE c.status='open' AND c.action IS NULL AND d.state='completed'
                   ORDER BY c.id LIMIT ?""",
                (limit,),
            ).fetchall()
        settled = 0
        for case_id, result in completed:
            try:
                settled += self.apply_completed_debate(case_id)
            except ValueError:
                # A malformed persisted result must not starve other leases.
                # Storage failures still propagate and can be retried.
                with self._db(write=True) as db:
                    db.execute(
                        """UPDATE case_debates SET state='failed',token=NULL,deadline=0,
                           result=NULL,error='InvalidCaseAdjudication' WHERE case_id=?
                           AND state='completed' AND result IS ? AND EXISTS(
                           SELECT 1 FROM cases WHERE id=? AND status='open' AND action IS NULL)""",
                        (case_id, result, case_id),
                    )
        return settled

    def apply_completed_debate(self, case_id):
        """Use one transaction for the searchable rewrite, verdict, and audit trail."""
        with self._db(write=True) as db:
            row = db.execute(
                """SELECT c.*,d.result FROM cases c JOIN case_debates d ON d.case_id=c.id
                   WHERE c.id=? AND c.status='open' AND c.action IS NULL AND d.state='completed'""",
                (case_id,),
            ).fetchone()
            if row is None:
                return False
            pair = (row["lhs"], row["rhs"])
            result = json.loads(row["result"] or "null")
            valid = _completed_feedback(result, pair)
            action = result["recommendation"] if valid else None
            existing = (
                _active_history_for_pair(db, pair)
                if valid and action != "keep_both"
                else None
            )
            rewrite = result.get("rewrite") if valid else None
            if not valid or (
                action != "keep_both"
                and existing is None
                and (
                    not isinstance(rewrite, str) or not 0 < len(rewrite.strip()) <= 4096
                )
            ):
                # Older advisory-only debates can lack a cited verdict or a
                # stand-alone rewrite. Re-run against the original evidence.
                db.execute(
                    "UPDATE case_debates SET state='queued',token=NULL,deadline=0,error=NULL WHERE case_id=?",
                    (case_id,),
                )
                return False

            rationale = result["rationale"].strip()
            merged = ""
            if action != "keep_both":
                if existing:
                    title, revision, _ = existing
                else:
                    linked = db.execute(
                        """SELECT t.title FROM history_members l JOIN history_members r USING(topic_id)
                        JOIN history_topics t ON t.id=l.topic_id WHERE l.claim_id=? AND r.claim_id=?
                        AND l.selected=1 AND r.selected=1 ORDER BY t.id LIMIT 1""",
                        pair,
                    ).fetchone()
                    if linked:
                        self._record_case_decision(
                            db,
                            case_id,
                            "defer",
                            f"{rationale} 议题《{linked['title']}》已收录双方记载，待核对正式依据。",
                            _ACTOR,
                        )
                        return True
                    # A pair-only debate cannot authenticate a decisive third
                    # record. Publish what each account says. Resolution is
                    # performed by the issue writer after checking authority.
                    quotes = [self._claim(db, i)["quote"] for i in pair]
                    lines = [
                        f"一份材料记载“{quotes[0]}”，另一份材料记载“{quotes[1]}”。"
                    ]
                    title, revision = self._save_debate_history(
                        db, row, pair, result, lines
                    )
                action = "defer"
                gap = (
                    result["missing_evidence"].strip()
                    or "需核实同次会议、同项议案的正式依据。"
                )
                rationale += " 待核实：" + gap
                rationale += f" 已保存《{title}》第 {revision} 版。"
            self._record_case_decision(db, case_id, action, rationale, _ACTOR, merged)
            return True

    def _save_debate_history(self, db, case, pair, result, lines):
        """Append only when the moderator identified the same specific question
        and source documents, and the cases have a common evidence claim.
        """
        left, right = (self._claim(db, i) for i in pair)
        question = result.get("rewrite_title")
        question = question.strip() if isinstance(question, str) else ""
        if len(question) > 100:
            question = ""
        group_key = json.dumps(
            [case["topic"], question, sorted({left["doc_id"], right["doc_id"]})],
            ensure_ascii=False,
        )
        prior = None
        if question:
            prior = db.execute(
                """SELECT t.id,t.title,p.report FROM case_history_groups g
                   JOIN history_topics t ON t.id=g.topic_id
                   JOIN history_publications p ON p.topic_id=t.id AND p.valid=1
                   WHERE g.group_key=? AND t.dirty=0 AND t.state='ready' AND t.revision=p.revision
                   AND p.actor=? AND EXISTS(SELECT 1 FROM history_members m WHERE m.topic_id=t.id
                        AND m.selected=1 AND m.claim_id IN (?,?))
                   AND NOT EXISTS(SELECT 1 FROM history_members m WHERE m.topic_id=t.id
                        AND m.selected!=1 AND m.claim_id IN (?,?))
                   AND (SELECT count(*) FROM history_members m WHERE m.topic_id=t.id AND m.selected=1) < ?
                   AND json_array_length(p.report,'$.sentences') < 16
                   ORDER BY t.id DESC LIMIT 1""",
                (group_key, _ACTOR, *pair, *pair, _LIMIT),
            ).fetchone()
        if prior:
            tid, title, raw = prior
            report = json.loads(raw)
        else:
            base = (
                question or f"{left['subject']}的{left['predicate']}：资料中的不同说法"
            )
            title = base[:240]
            if db.execute(
                "SELECT 1 FROM history_topics WHERE title=?", (title,)
            ).fetchone():
                title = f"{title}（案件 {case['id']}）"
                while db.execute(
                    "SELECT 1 FROM history_topics WHERE title=?", (title,)
                ).fetchone():
                    title += "·"
            tid = db.execute(
                "INSERT INTO history_topics(title) VALUES(?)", (title,)
            ).lastrowid
            db.execute("INSERT INTO case_history_groups VALUES(?,?)", (tid, group_key))
            report = {"sentences": [], "gaps": [], "critique": [], "current": []}
        # Unchanged links remain selected and unmodified. Never change or
        # unset an operator exclusion to append a case.
        db.executemany(
            "INSERT OR IGNORE INTO history_members VALUES(?,?,1,0)",
            ((tid, i) for i in pair),
        )
        for paragraph in lines:
            matching = next(
                (line for line in report["sentences"] if line["text"] == paragraph),
                None,
            )
            if matching:
                matching["evidence_ids"] = list(
                    dict.fromkeys([*matching["evidence_ids"], *pair])
                )
            else:
                report["sentences"].append(
                    {"text": paragraph, "evidence_ids": list(pair)}
                )
        gap = result["missing_evidence"].strip()
        if gap and gap not in report["gaps"]:
            report["gaps"].append(gap)
        self._save_draft(db, tid, report)
        _publish_saved_report(db, tid, _ACTOR, False, "ai")
        rev = db.execute(
            "SELECT revision FROM history_topics WHERE id=?", (tid,)
        ).fetchone()[0]
        return title, rev
