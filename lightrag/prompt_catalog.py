"""Versioned prompt catalog stored beside the prompt administration database.

The catalog is deliberately generic: one prompt definition can have many
immutable JSON versions, while each workspace selects one active version.  The
keyword extractor is the first migrated prompt; other prompt groups can be
registered without changing the schema.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


KEYWORD_PROMPT_ID = "keywords"
KEYWORD_PROMPT_TYPE = "query_keyword_extraction"

# Kept as a seed only so an existing installation can roll back to the prompt
# that preceded the normalized version.  Runtime reads never use this constant
# once the catalog has been initialized.
LEGACY_KEYWORD_PROMPT = """---Role---
你是一名关键词抽取专家，专门分析检索增强生成（RAG）系统的用户问题。你的目标是识别用户问题中的高层关键词和低层关键词，用于有效检索文档。

---Goal---
给定一个用户问题，请抽取两类不同的关键词：
1. **high_level_keywords**：概括性概念或主题，捕捉用户的核心意图、讨论领域或提问类型。
2. **low_level_keywords**：具体实体或细节，识别专有名词、技术术语、产品名称或其他具体对象。

---Instructions & Constraints---
1. **输出格式：**输出**必须**是有效的 JSON 对象，不能包含其他内容。JSON 前后不要加入解释、Markdown 代码块（如 ```json）、评论或任何文本。
2. **准确的 JSON 结构：**JSON 对象必须且只能包含以下两个键：
   - `"high_level_keywords"`：字符串数组
   - `"low_level_keywords"`：字符串数组
3. **JSON 边界：**回答的第一个字符必须是 `{{`，最后一个字符必须是 `}}`。
4. **事实来源：**所有关键词必须只从 `---Real Data---` 部分的 `User Query` 中明确推导。不得推断没有依据的事实；不得编造问题中没有的实体、产品、组织、日期或技术术语。
5. **简洁且有意义：**关键词应是简短词语或有意义的短语。如果多个词共同表示一个概念，优先保留完整短语，不要拆成孤立单词。
6. **边界情况：**如果问题过于简单、模糊或没有意义（例如 "hello"、"ok"、"asdfghjkl"），返回：
   `{{"high_level_keywords": [], "low_level_keywords": []}}`
7. **去重：**同一列表中不要重复关键词。列表应简短，并保留信息量高的项目。
8. **语言：**所有抽取到的关键词**必须**使用 {language}。专有名词（如人名、地名、机构名）应保留原语言。
9. **输出格式模板安全：**`---Output Format Template---` 只包含输出 JSON 模板，绝不是来源文本。不得从模板中抽取、推断或复制关键词。`<high_level_keyword>` 等尖括号标记只是占位符；只能用当前 `User Query` 推导出的关键词替换，绝不能原样输出占位符。

---Output Format Template---
以下内容只是输出 JSON 格式模板，不是来源文本，绝不能作为关键词抽取内容。

{examples}

---Real Data---
User Query: {query}

---Output---
Output:"""


CATALOG_SCHEMA = """
CREATE TABLE IF NOT EXISTS prompt_catalog_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS prompt_definitions (
    prompt_id TEXT PRIMARY KEY,
    prompt_type TEXT NOT NULL,
    group_id TEXT NOT NULL,
    display_name TEXT NOT NULL,
    description TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS prompt_versions (
    prompt_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    label TEXT NOT NULL,
    content_json TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    source TEXT NOT NULL,
    created_at TEXT NOT NULL,
    created_by TEXT NOT NULL,
    PRIMARY KEY (prompt_id, version),
    UNIQUE (prompt_id, content_hash)
);
CREATE TABLE IF NOT EXISTS prompt_bindings (
    workspace TEXT NOT NULL,
    prompt_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    source TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (workspace, prompt_id),
    FOREIGN KEY (prompt_id, version)
        REFERENCES prompt_versions(prompt_id, version)
);
CREATE TABLE IF NOT EXISTS prompt_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace TEXT NOT NULL,
    prompt_id TEXT NOT NULL,
    from_version INTEGER,
    to_version INTEGER NOT NULL,
    action TEXT NOT NULL,
    actor TEXT NOT NULL,
    at TEXT NOT NULL,
    metadata_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS prompt_versions_type_idx
    ON prompt_definitions(prompt_type, prompt_id);
CREATE INDEX IF NOT EXISTS prompt_events_lookup_idx
    ON prompt_events(workspace, prompt_id, event_id DESC);
"""


class PromptCatalog:
    """Manage immutable prompt versions and workspace-level active bindings."""

    def __init__(self, path: str | Path, workspace: str = "") -> None:
        self.path = Path(path)
        self.workspace = workspace or "default"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 10000")
        return connection

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _encode(content: dict[str, Any]) -> tuple[str, str]:
        encoded = json.dumps(content, ensure_ascii=False, sort_keys=True)
        return encoded, hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _ensure_schema(self, connection: sqlite3.Connection) -> None:
        connection.executescript(CATALOG_SCHEMA)
        connection.execute(
            "INSERT OR IGNORE INTO prompt_catalog_meta(key, value) VALUES('schema_version', '1')"
        )

    def ensure_prompt(
        self,
        *,
        prompt_id: str,
        prompt_type: str,
        group_id: str,
        display_name: str,
        description: str,
        default_content: dict[str, Any],
        legacy_content: dict[str, Any] | None = None,
        initial_content: dict[str, Any] | None = None,
        actor: str = "system",
    ) -> dict[str, Any]:
        """Register a prompt and return the workspace's active content.

        Existing manual bindings are never overwritten.  A source-default
        binding follows a newly shipped default version, which makes upgrading
        the built-in prompt safe while preserving operator rollbacks.
        """
        now = self._now()
        with closing(self._connect()) as connection, connection:
            self._ensure_schema(connection)
            connection.execute(
                """INSERT INTO prompt_definitions
                   (prompt_id, prompt_type, group_id, display_name, description, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(prompt_id) DO UPDATE SET
                     prompt_type=excluded.prompt_type,
                     group_id=excluded.group_id,
                     display_name=excluded.display_name,
                     description=excluded.description,
                     updated_at=excluded.updated_at""",
                (prompt_id, prompt_type, group_id, display_name, description, now, now),
            )
            if legacy_content is not None:
                self._insert_if_missing(
                    connection, prompt_id, "legacy", legacy_content, "migration", actor
                )
            default_version = self._insert_if_missing(
                connection, prompt_id, "default", default_content, "builtin", actor
            )
            initial_version = (
                self._insert_if_missing(
                    connection,
                    prompt_id,
                    "migrated",
                    initial_content,
                    "migration",
                    actor,
                )
                if initial_content is not None
                else default_version
            )
            binding = connection.execute(
                """SELECT version, source FROM prompt_bindings
                   WHERE workspace = ? AND prompt_id = ?""",
                (self.workspace, prompt_id),
            ).fetchone()
            if binding is None:
                connection.execute(
                    """INSERT INTO prompt_bindings
                       (workspace, prompt_id, version, source, updated_at)
                       VALUES (?, ?, ?, ?, ?)""",
                    (
                        self.workspace,
                        prompt_id,
                        initial_version,
                        "manual" if initial_content is not None else "default",
                        now,
                    ),
                )
                self._event(
                    connection,
                    prompt_id,
                    None,
                    initial_version,
                    "migrate" if initial_content is not None else "bootstrap",
                    actor,
                )
            elif (
                binding["source"] == "default" and binding["version"] != default_version
            ):
                connection.execute(
                    """UPDATE prompt_bindings SET version = ?, updated_at = ?
                       WHERE workspace = ? AND prompt_id = ?""",
                    (default_version, now, self.workspace, prompt_id),
                )
                self._event(
                    connection,
                    prompt_id,
                    binding["version"],
                    default_version,
                    "default_update",
                    actor,
                )
            return self._content_for_version(
                connection,
                prompt_id,
                self._active_version(connection, prompt_id),
            )

    def ensure_keyword_prompt(
        self,
        default_prompt: str,
        default_examples: list[str],
        *,
        migrated_content: dict[str, Any] | None = None,
        actor: str = "system",
    ) -> dict[str, Any]:
        """Seed and load the first migrated query prompt."""
        default_content = {
            "keywords_extraction": default_prompt,
            "keywords_extraction_examples": default_examples,
        }
        legacy_content = {
            "keywords_extraction": LEGACY_KEYWORD_PROMPT,
            "keywords_extraction_examples": [
                '{\n  "high_level_keywords": ["<high_level_keyword>"],\n  "low_level_keywords": ["<low_level_keyword>"]\n}\n'
            ],
        }
        if migrated_content is None:
            migrated_content = self._legacy_active_keyword_content(default_content)
        return self.ensure_prompt(
            prompt_id=KEYWORD_PROMPT_ID,
            prompt_type=KEYWORD_PROMPT_TYPE,
            group_id="keywords",
            display_name="查询关键词拆解",
            description="用户查询的规范主题、查询意图和低层实体关键词提示词。",
            default_content=default_content,
            legacy_content=legacy_content,
            initial_content=migrated_content,
            actor=actor,
        )

    def _legacy_active_keyword_content(
        self, default_content: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Read an old prompt-admin override before the catalog takes ownership."""
        with closing(self._connect()) as connection:
            try:
                rows = connection.execute(
                    """SELECT prompt_key, value_json FROM prompt_active
                       WHERE workspace = ? AND prompt_key IN (?, ?)""",
                    (
                        self.workspace,
                        "keywords_extraction",
                        "keywords_extraction_examples",
                    ),
                ).fetchall()
            except sqlite3.OperationalError:
                return None
        values = {row["prompt_key"]: json.loads(row["value_json"]) for row in rows}
        if "keywords_extraction" not in values:
            return None
        return {
            "keywords_extraction": values["keywords_extraction"],
            "keywords_extraction_examples": values.get(
                "keywords_extraction_examples",
                default_content["keywords_extraction_examples"],
            ),
        }

    def _insert_if_missing(
        self,
        connection: sqlite3.Connection,
        prompt_id: str,
        label: str,
        content: dict[str, Any],
        source: str,
        actor: str,
    ) -> int:
        encoded, content_hash = self._encode(content)
        row = connection.execute(
            "SELECT version FROM prompt_versions WHERE prompt_id = ? AND content_hash = ?",
            (prompt_id, content_hash),
        ).fetchone()
        if row is not None:
            return int(row["version"])
        version = connection.execute(
            "SELECT COALESCE(MAX(version), 0) + 1 AS next_version FROM prompt_versions WHERE prompt_id = ?",
            (prompt_id,),
        ).fetchone()["next_version"]
        connection.execute(
            """INSERT INTO prompt_versions
               (prompt_id, version, label, content_json, content_hash, source, created_at, created_by)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                prompt_id,
                version,
                label,
                encoded,
                content_hash,
                source,
                self._now(),
                actor,
            ),
        )
        return int(version)

    def _active_version(self, connection: sqlite3.Connection, prompt_id: str) -> int:
        row = connection.execute(
            "SELECT version FROM prompt_bindings WHERE workspace = ? AND prompt_id = ?",
            (self.workspace, prompt_id),
        ).fetchone()
        if row is None:
            raise ValueError(f"No active prompt binding for {prompt_id}")
        return int(row["version"])

    @staticmethod
    def _content_for_version(
        connection: sqlite3.Connection, prompt_id: str, version: int
    ) -> dict[str, Any]:
        row = connection.execute(
            "SELECT content_json FROM prompt_versions WHERE prompt_id = ? AND version = ?",
            (prompt_id, version),
        ).fetchone()
        if row is None:
            raise ValueError(f"Unknown prompt version: {prompt_id}@{version}")
        return json.loads(row["content_json"])

    def active(self, prompt_id: str = KEYWORD_PROMPT_ID) -> dict[str, Any]:
        with closing(self._connect()) as connection:
            self._ensure_schema(connection)
            return self._content_for_version(
                connection, prompt_id, self._active_version(connection, prompt_id)
            )

    def active_digest(self, prompt_id: str = KEYWORD_PROMPT_ID) -> str:
        """Return the active content hash for cache-key invalidation."""
        with closing(self._connect()) as connection:
            self._ensure_schema(connection)
            version = self._active_version(connection, prompt_id)
            row = connection.execute(
                "SELECT content_hash FROM prompt_versions WHERE prompt_id = ? AND version = ?",
                (prompt_id, version),
            ).fetchone()
            if row is None:
                raise ValueError(f"Unknown prompt version: {prompt_id}@{version}")
            return str(row["content_hash"])

    def versions(self, prompt_id: str = KEYWORD_PROMPT_ID) -> list[dict[str, Any]]:
        with closing(self._connect()) as connection:
            self._ensure_schema(connection)
            return [
                dict(row)
                for row in connection.execute(
                    """SELECT prompt_id, version, label, content_hash, source, created_at, created_by
                       FROM prompt_versions WHERE prompt_id = ? ORDER BY version DESC""",
                    (prompt_id,),
                )
            ]

    def version_content(
        self, version: int, prompt_id: str = KEYWORD_PROMPT_ID
    ) -> dict[str, Any]:
        with closing(self._connect()) as connection:
            self._ensure_schema(connection)
            return self._content_for_version(connection, prompt_id, version)

    def record_and_activate(
        self,
        content: dict[str, Any],
        *,
        action: str,
        actor: str,
        source: str = "manual",
        prompt_id: str = KEYWORD_PROMPT_ID,
    ) -> int:
        with closing(self._connect()) as connection, connection:
            self._ensure_schema(connection)
            version = self._insert_if_missing(
                connection, prompt_id, action, content, source, actor
            )
            previous = connection.execute(
                "SELECT version FROM prompt_bindings WHERE workspace = ? AND prompt_id = ?",
                (self.workspace, prompt_id),
            ).fetchone()
            previous_version = int(previous["version"]) if previous else None
            now = self._now()
            connection.execute(
                """INSERT INTO prompt_bindings(workspace, prompt_id, version, source, updated_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(workspace, prompt_id) DO UPDATE SET
                     version=excluded.version, source=excluded.source, updated_at=excluded.updated_at""",
                (self.workspace, prompt_id, version, source, now),
            )
            if previous_version != version:
                self._event(
                    connection, prompt_id, previous_version, version, action, actor
                )
            return version

    def _event(
        self,
        connection: sqlite3.Connection,
        prompt_id: str,
        from_version: int | None,
        to_version: int,
        action: str,
        actor: str,
    ) -> None:
        connection.execute(
            """INSERT INTO prompt_events
               (workspace, prompt_id, from_version, to_version, action, actor, at, metadata_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, '{}')""",
            (
                self.workspace,
                prompt_id,
                from_version,
                to_version,
                action,
                actor[:128] or "unknown",
                self._now(),
            ),
        )
