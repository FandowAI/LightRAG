# Local Prompt Catalog

`prompt_admin/prompts.sqlite3` contains the existing prompt-editor tables and
the versioned prompt catalog. The catalog is intentionally generic even though
only the query-keyword prompt is migrated initially.

## Catalog tables

- `prompt_definitions`: stable prompt identity, type, group, and description.
- `prompt_versions`: immutable JSON snapshots. A snapshot may contain several
  fields, so a multi-part prompt is rolled back atomically.
- `prompt_bindings`: the active version for each workspace and prompt.
- `prompt_events`: append-only bootstrap, publish, default-update, and rollback
  audit events.

The first definition is `keywords` with type
`query_keyword_extraction`. Version 1 preserves the previous Chinese prompt;
the normalized prompt is the default active version. A manual binding is not
overwritten when a new built-in default is shipped.

## Runtime loading

`LightRAG.__post_init__` initializes the catalog under the instance's working
directory and reads the active keyword version before query extraction. The
other prompt groups continue to use their existing loading path until they are
explicitly migrated.

## Version API

- `GET /prompt-admin/keywords/versions` lists immutable versions.
- `POST /prompt-admin/keywords/rollback` with `revision` and `target_version`
  activates a previous version and writes a new audit/history record.

The old prompt-editor draft/publish/reset API remains compatible. Publishing a
keyword prompt also creates or activates a catalog version.
