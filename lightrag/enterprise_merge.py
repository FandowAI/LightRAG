"""Enterprise decisions inside the server's existing serialized merge window."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from contextlib import closing

from lightrag.constants import GRAPH_FIELD_SEP
from lightrag.enterprise_identity import (
    IdentityRegistry,
    compatible,
    normalize_name,
)
from lightrag.enterprise_knowledge import alias_rows, identity_scope


class EnterpriseResolver:
    """Resolve typed, scope-compatible candidates by score before writing anchors."""

    def __init__(self, manager):
        self.manager = manager
        self.rag = manager.rag
        self.registry = IdentityRegistry()
        with closing(manager._connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS enterprise_aliases (
                workspace TEXT NOT NULL, alias TEXT NOT NULL, entity_name TEXT NOT NULL,
                entity_type TEXT NOT NULL, PRIMARY KEY(workspace, alias, entity_name))""")
            db.execute(
                "CREATE INDEX IF NOT EXISTS enterprise_alias_type ON enterprise_aliases(workspace, alias, entity_type)"
            )
            # Publication replaces all aliases of each changed entity. The
            # alias-first indexes would scan the workspace once per name.
            db.execute(
                "CREATE INDEX IF NOT EXISTS enterprise_alias_entity "
                "ON enterprise_aliases(workspace, entity_name)"
            )

    def aliases(self, name: str, kind: str) -> list[str]:
        with closing(self.manager._connect()) as db:
            return self._alias_targets(db, normalize_name(name), kind)

    def _alias_targets(self, db, alias, kind):
        return [
            r[0]
            for r in db.execute(
                "SELECT entity_name FROM enterprise_aliases WHERE workspace=? AND alias=? AND entity_type=? LIMIT 32",
                (self.manager.workspace, alias, kind),
            )
        ]

    def delete_aliases(self, names) -> None:
        with closing(self.manager._connect()) as db, db:
            db.executemany(
                "DELETE FROM enterprise_aliases WHERE workspace=? AND entity_name=?",
                ((self.manager.workspace, name) for name in names),
            )

    def clear_aliases(self) -> None:
        with closing(self.manager._connect()) as db, db:
            db.execute(
                "DELETE FROM enterprise_aliases WHERE workspace=?",
                (self.manager.workspace,),
            )

    async def sync_aliases(
        self, names, *, nodes: dict[str, dict] | None = None
    ) -> None:
        if nodes is None:
            names = list(names)
            nodes = await self.manager._get_nodes_batch(names)
        records = []
        for name in names:
            node = nodes.get(name)
            if not node:
                continue
            kind = self.manager._type(node.get("entity_type"))
            if not kind:
                continue
            aliases = {
                name,
                *(
                    r["name"]
                    for r in alias_rows(node)
                    if isinstance(r.get("name"), str)
                ),
            }
            records.extend(
                (self.manager.workspace, normalize_name(alias), name, kind)
                for alias in aliases
            )
        with closing(self.manager._connect()) as db, db:
            db.executemany(
                "DELETE FROM enterprise_aliases WHERE workspace=? AND entity_name=?",
                ((self.manager.workspace, name) for name in names),
            )
            db.executemany(
                "INSERT OR REPLACE INTO enterprise_aliases VALUES (?,?,?,?)", records
            )

    @staticmethod
    def _separate_name(name: str, key: tuple, rows: list[dict]) -> str:
        digest = hashlib.sha256(
            json.dumps(
                [key, sorted({str(r.get("source_id", "")) for r in rows})],
                ensure_ascii=False,
                sort_keys=True,
            ).encode()
        ).hexdigest()[:12]
        suffix = f" [{digest}]"
        prefix = name.encode()[: 512 - len(suffix.encode())].decode(errors="ignore")
        return prefix + suffix

    async def _prefetch_committed(self, groups, settings):
        """Read candidates under the existing merge lock; decisions stay in input order.

        Registered aliases can bypass similarity entirely. Leave their fallback
        lookup lazy so an authoritative match never depends on a vector search.
        """
        if not settings.enabled:
            return {}, {}, {}
        requests = {}
        alias_keys = {}
        names = {}
        for (name, kind, _scope), rows in groups.items():
            registered = self.registry.index.get(normalize_name(name))
            if registered:
                for entry in registered:
                    names[entry["canonical_name"]] = None
                continue
            if not kind:
                continue
            names[name] = None
            requests[name, kind] = None
            alias_keys[normalize_name(name), kind] = None
            for row in rows:
                for alias in row.get("aliases", []):
                    if isinstance(alias, str):
                        alias_keys[normalize_name(alias), kind] = None
        if not names:
            return {}, {}, {}
        with closing(self.manager._connect()) as db:
            aliases = {key: self._alias_targets(db, *key) for key in alias_keys}
        for targets in aliases.values():
            names.update(dict.fromkeys(targets))
        nodes = await self.manager._get_nodes_batch(list(names), identity_only=True)
        cached = {name: nodes.get(name) for name in names}
        hits = await self.manager.candidates_many(
            list(requests), settings, graph_nodes=cached
        )
        return cached, aliases, hits

    async def resolve(self, results: list, settings) -> tuple[list, list[dict]]:
        groups = defaultdict(list)
        chunk_keys = []
        for nodes, _ in results:
            keys = defaultdict(set)
            for name, rows in nodes.items():
                for row in rows:
                    key = (
                        name,
                        self.manager._type(row.get("entity_type")),
                        json.dumps(identity_scope(row), sort_keys=True),
                    )
                    groups[key].append(row)
                    keys[name].add(key)
            chunk_keys.append(keys)
        committed, aliases, vector_hits = await self._prefetch_committed(
            groups, settings
        )
        graph_cache = {
            name: {**node, "identity_scope": self.registry.normalize_scope(node)}
            if node
            else None
            for name, node in committed.items()
        }
        blocked = {}
        while True:
            mapping, decisions, semantic = await self._resolve_groups(
                groups, settings, aliases, vector_hits, graph_cache, blocked
            )
            conflicts = self._vector_conflicts(results, chunk_keys, mapping, semantic)
            if not conflicts:
                break
            # A changed target can alter later provisional alias decisions.
            # Replay from the same committed snapshot; each pass blocks new keys.
            blocked.update(conflicts)
        return self._rewrite(results, mapping), decisions

    @staticmethod
    def _vector_conflicts(results, chunk_keys, mapping, semantic):
        conflicts = {}
        if not semantic:
            return conflicts
        by_name = defaultdict(set)
        for key in mapping:
            by_name[key[0]].add(key)
        for (_, edges), keys in zip(results, chunk_keys, strict=True):
            buckets = defaultdict(list)
            for group in keys.values():
                for key in group:
                    buckets[mapping[key][0], key[1]].append(key)
            for group in buckets.values():
                if len({key[0] for key in group}) > 1:
                    for key in group:
                        if key in semantic:
                            conflicts.setdefault(key, "separate_coextracted")
            for left, right in edges:
                if left == right:
                    continue
                # Endpoints sometimes appear only in a different chunk. Also
                # account for the literal fallback used when rewriting edges.
                left_keys = keys.get(left, by_name.get(left, ()))
                right_keys = keys.get(right, by_name.get(right, ()))
                left_targets = {mapping[key][0] for key in left_keys}
                right_targets = {mapping[key][0] for key in right_keys}
                if left not in keys:
                    left_targets.add(left)
                if right not in keys:
                    right_targets.add(right)
                shared = left_targets & right_targets
                if shared:
                    for key in (*left_keys, *right_keys):
                        if key in semantic and mapping[key][0] in shared:
                            conflicts[key] = "separate_relation"
        return conflicts

    async def _resolve_groups(
        self, groups, settings, aliases, vector_hits, graph_cache, blocked
    ):
        graph = self.rag.chunk_entity_relation_graph
        mapping, provisional, decisions = {}, {}, []
        # Exact labels only, just like the same-document comparison below.
        # Replacing a provisional target also replaces its observed aliases.
        by_label = defaultdict(set)
        semantic = set()

        async def get_node(name):
            if name in provisional:
                return provisional[name]
            if name not in graph_cache:
                value = await graph.get_node(name)
                graph_cache[name] = (
                    {**value, "identity_scope": self.registry.normalize_scope(value)}
                    if value
                    else None
                )
            return graph_cache[name]

        for key, rows in groups.items():
            name, kind, _ = key
            node = {
                **rows[0],
                "entity_type": kind,
                "source_id": GRAPH_FIELD_SEP.join(
                    dict.fromkeys(str(r.get("source_id", "")) for r in rows)
                ),
                "description": "\n".join(
                    dict.fromkeys(r.get("description", "") for r in rows)
                ),
            }
            node["identity_scope"] = self.registry.normalize_scope(node)
            registered = self.registry.match(name, node)
            target, target_kind = None, kind
            reason = "new"
            ranked = []
            if registered:
                canonical = registered["canonical_name"]
                existing = await get_node(canonical)
                expected_scope = self.registry.normalize_scope(
                    {"identity_scope": registered.get("scope", {})}
                )
                expected = {"identity_scope": expected_scope}
                registry_kind = (
                    kind
                    if registered["entity_type"] == "*"
                    else registered["entity_type"]
                )
                valid_types = {
                    registry_kind,
                    *registered.get("accepted_observed_types", []),
                }
                if not existing or (
                    compatible(existing, expected)
                    and compatible(existing, node)
                    and existing.get("entity_type") in valid_types
                ):
                    target, target_kind = canonical, registry_kind
                    node["identity_scope"] = {**expected_scope, **identity_scope(node)}
                    reason = "verified_registry"
            if target is None and kind and settings.enabled:
                candidates = {}
                exact = await get_node(name)
                labels = {
                    name,
                    *(
                        a
                        for r in rows
                        for a in r.get("aliases", [])
                        if isinstance(a, str)
                    ),
                }
                for label in labels:
                    targets = aliases.get((normalize_name(label), kind))
                    if targets is None:
                        targets = self.aliases(label, kind)
                    for candidate_name in targets:
                        candidate = await get_node(candidate_name)
                        if (
                            candidate
                            and self.manager._type(candidate.get("entity_type")) == kind
                        ):
                            candidates[candidate_name] = {
                                "name": candidate_name,
                                "node": candidate,
                                "score": 1.0,
                            }
                if exact and self.manager._type(exact.get("entity_type")) == kind:
                    candidates[name] = {"name": name, "node": exact, "score": 1.0}
                matches = set()
                for label in labels:
                    matches.update(by_label.get(label, ()))
                for candidate_name in matches:
                    candidate = provisional[candidate_name]
                    if kind == self.manager._type(candidate.get("entity_type")):
                        candidates[candidate_name] = {
                            "name": candidate_name,
                            "node": candidate,
                            "score": 1.0,
                        }
                hits = vector_hits.get((name, kind))
                if hits is None:
                    hits = await self.manager.candidates(name, kind, settings)
                    vector_hits[name, kind] = hits
                explicit = set(candidates)
                for hit in hits:
                    candidate = await get_node(hit["name"])
                    if candidate:
                        candidates.setdefault(hit["name"], {**hit, "node": candidate})
                ranked = sorted(
                    (c for c in candidates.values() if compatible(node, c["node"])),
                    key=lambda c: (-c["score"], c["name"]),
                )
                if ranked:
                    target = self.manager._select(ranked, settings)
                    if target:
                        reason = "merged"
                        if target not in explicit:
                            if key in blocked:
                                target, reason = None, blocked[key]
                            else:
                                semantic.add(key)
                    elif ranked[0]["score"] < settings.similarity_threshold:
                        reason = "below_threshold"
                    else:
                        reason = "ambiguous_margin"
                elif candidates:
                    reason = "separate_scope"
            if target is None:
                target = name
                if await get_node(target):
                    target = self._separate_name(name, key, rows)
                    existing = await get_node(target)
                    if existing and not compatible(existing, node):
                        raise ValueError("Deterministic separate identity collision")
            mapping[key] = (target, target_kind, identity_scope(node))
            previous = provisional.get(target, {})
            if settings.enabled:
                for label in previous.get("aliases", ()):
                    by_label[label].discard(target)
                by_label[target].add(target)
                for label in node.get("aliases", ()):
                    by_label[label].add(target)
            provisional[target] = {
                **node,
                "entity_name": target,
                "entity_type": target_kind,
                "source_id": GRAPH_FIELD_SEP.join(
                    dict.fromkeys(
                        (
                            str(previous.get("source_id", ""))
                            + GRAPH_FIELD_SEP
                            + node["source_id"]
                        ).split(GRAPH_FIELD_SEP)
                    )
                ),
            }
            decisions.append(
                {
                    "source": name,
                    "target": target,
                    "reason": reason,
                    "judgment": None,
                    "best_score": ranked[0]["score"] if ranked else None,
                    "runner_up_score": ranked[1]["score"] if len(ranked) > 1 else None,
                    "registry_sha256": self.registry.digest,
                }
            )

        return mapping, decisions, semantic

    def _rewrite(self, results, mapping):
        rewritten = []
        for nodes, edges in results:
            output, relations, endpoints = (
                defaultdict(list),
                defaultdict(list),
                defaultdict(set),
            )
            for name, rows in nodes.items():
                for row in rows:
                    key = (
                        name,
                        self.manager._type(row.get("entity_type")),
                        json.dumps(identity_scope(row), sort_keys=True),
                    )
                    target, kind, scope = mapping[key]
                    fragment = {
                        **row,
                        "entity_name": target,
                        "entity_type": kind,
                        "identity_scope": scope,
                        "_resolution_aliases": [
                            {
                                "name": name,
                                "source_id": row.get("source_id"),
                                "entity_type": row.get("entity_type"),
                                "scope": identity_scope(row),
                                "canonical_scope": scope,
                            }
                        ],
                    }
                    output[target].append(fragment)
                    endpoints[name].add(target)
            for (src, tgt), rows in edges.items():
                left, right = endpoints.get(src, {src}), endpoints.get(tgt, {tgt})
                if len(left) != 1 or len(right) != 1:
                    # Preserve the whole source for retry, rather than attaching
                    # a relation to one arbitrarily selected same-name object.
                    raise ValueError(
                        "A relation has ambiguous same-name identity endpoints"
                    )
                src, tgt = next(iter(left)), next(iter(right))
                if src != tgt:
                    relations[tuple(sorted((src, tgt)))].extend(
                        {**r, "src_id": src, "tgt_id": tgt} for r in rows
                    )
            rewritten.append((dict(output), dict(relations)))
        return rewritten
