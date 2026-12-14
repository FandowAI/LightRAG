# Entity name resolution during graph ingestion

This optional overlay is active for the server's Neo4j + Milvus configuration. It does not change the ordinary entity vector collection or query behavior. Settings are stored per workspace in `entity_merge_settings.sqlite3` under `WORKING_DIR`; the separate Milvus collection is `<workspace>_name_entities_<embedding-model>_<dimension>d`.

When `ENTERPRISE_KNOWLEDGE_ENABLED=true`, the enterprise overlay keeps verified
glossary mappings, explicit scope checks, and indexed aliases, then selects
candidates using the same similarity and margin thresholds. It does not call an
LLM to verify identity. See
[EnterpriseKnowledgeMigration.md](EnterpriseKnowledgeMigration.md) for the
enterprise selection rules and alias lifecycle. The locking, journal, and
name-index publication contracts still apply.

## Legacy decision (enterprise overlay disabled)

For each extracted entity name, look only at the committed name collection from earlier merge operations. Names extracted in the same batch are not inserted into that collection until the batch graph merge has completed. The name vector is generated from the name alone; the existing `entities` collection still embeds the name plus description. Only candidates with the same normalized entity type enter the top-K ranking. The best candidate is selected when cosine score is at least `similarity_threshold` and the difference to the second same-type candidate is at least `margin_threshold`. A single candidate needs no margin. Exact names continue through the existing graph identity path. Missing or conflicting extracted types bypass semantic resolution.

Mapping happens before the document's `full_entities` / `full_relations` write-ahead anchors, or before the custom-chunk operation journal. Both node keys and relationship endpoints are rewritten. Parallel merge operations use a workspace lock across resolution, anchor creation, graph mutation, and name-index publication. The existing merge code deduplicates relation endpoint pairs.

## Evidence that names refer to separate entities

When two distinct names are extracted as entities of the same type in one
chunk, the resolver withdraws vector matches that would map them to the same
node and records `separate_coextracted`. A relationship between distinct
endpoints also blocks a vector match that would erase that edge and takes
precedence in reporting (`separate_relation`). Both rules apply when one
name already identifies the committed node. The enterprise resolver retains
explicit identity evidence such as verified registry aliases. Names that
appear in separate chunks can still resolve to the same node in the absence
of a conflicting relationship. The single-name preview lacks this context.

## Persistence and recovery

The name collection is flushed after successful graph writes and before the document is marked `PROCESSED`. If this flush fails, ingestion fails loudly; the document remains eligible for retry. The name collection and Neo4j have no cross-store transaction. An interrupted write can leave an indexed name that a later purge removes from the graph; candidate selection always verifies that the graph node still exists and has the indexed type, so such an entry cannot authorize a wrong merge. The document purge and manual entity edit/delete paths remove or refresh name entries. Clearing documents drops the collection but leaves settings intact.

One residue remains: a stale name entry may occupy a top-K search slot before the graph existence check. It can temporarily prevent an otherwise eligible merge, in which case a new node is retained rather than unrelated nodes being combined. A full clear or reindex removes that residue. Because this workspace was cleared before the feature was added, no historical backfill is required for this deployment.

Settings are read at the start of each resolution and take effect on future documents without restart. Changing thresholds does not retroactively split or combine graph nodes. The UI preview is read-only and uses the saved settings.

Processed document metadata includes counts for `merged`, `exact_name`, `no_same_type_candidate`, `below_threshold`, `ambiguous_margin`, `separate_relation`, `separate_coextracted`, and `invalid_type`. These counters describe the extracted names in that document; they are not counts of graph nodes or relation rows.

## Merge performance

Managed Neo4j/Milvus workers can opt into exact vector caching with a private
`embedding-cache.json` next to their `generation-*` directories. Bind `batch`
and `revision` to the active IDs, `socket` to a private Redis Unix socket,
`timeout` to the provider timeout in seconds and `space` to the effective model
version and preprocessing policy. Change `space` whenever an upstream model,
prefix or truncation policy changes behind an unchanged endpoint. Remove the
file and restart the worker to opt out. Redis is disposable: use a bounded
instance with eviction, no persistence and no TCP listener.

`precompute` is outside `lock_wait` and `lock_held`. Only embeddings of exact
inputs are reusable; asymmetric contexts have distinct keys. The merge pins
these vectors locally until publication. Candidate lists, alias lookups and
all graph decisions still use the latest committed state under the lock.
Rewritten names not known beforehand can still require a provider call.
Redis failures bypass the cache; provider and publication errors propagate.
The worker logs cumulative local reuse, shared calls, Redis hits and remote
inputs separately. A restarted worker starts new counters.

Name resolution batches Neo4j reads and groups Milvus searches by entity type. Each input name keeps its own top-K ranking. The enterprise resolver applies scope, glossary and provisional same-document decisions in source order. The name index and the enterprise alias index share one read of the graph nodes after the graph write.

For ordinary document ingestion, `metadata.entity_merge.timings_seconds` records `lock_wait`, `lock_held`, `resolve`, `merge_nodes_and_edges` and `sync_candidates`. The last three timings are included in `lock_held`; adding all five would double-count them. Compare `lock_wait` to `lock_held` for documents in the same workspace, then inspect the three stages to locate the cost. A failed merge logs the document ID and available timings. Pre-existing document records can lack these fields.
