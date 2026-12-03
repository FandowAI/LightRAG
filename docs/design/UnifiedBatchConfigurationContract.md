# Unified Workspace and Batch Configuration Contract

## Purpose

The default workspace and managed batches must not have two independently
maintained copies of model, prompt, extraction, enterprise, and parser
configuration. A batch is a storage-isolated execution of a versioned
workspace profile, not a second configuration product.

## Configuration layers

The control plane owns three layers:

1. **Workspace profile** — the current source-of-truth profile for `h200_lightrag`.
   It contains model references, role settings, parser/chunking settings,
   extraction format, enterprise identity settings, cache policy, and the
   workflow prompt source files.
2. **Batch revision** — an immutable snapshot of the workspace profile plus
   batch-specific input, output, and retrieval settings. It owns copied prompt
   files and never follows a live workspace path.
3. **Runtime lease** — the compiled environment for one revision/generation.
   It is derived only from the revision and deployment policy.

Secrets remain in a credential reference. A model key is never copied into a
profile or revision. Changing a secret value is a credential rotation; changing
model name, endpoint, timeout, or provider options creates a new profile
version and therefore a new batch revision when applied.

## New batch behavior

Creating a batch with no explicit profile selection copies the current workspace
profile and current workflow prompt bundle. It still receives a unique workspace,
storage directories, vector collections, input directory, and output directory.
No batch may inherit the production workspace's storage identity.

The create response records the source profile version and prompt bundle digest.
The UI displays both before creation and in the batch configuration page.

## Prompt registry

The workspace defaults are the source files referenced by the canonical recipe.
For the active `scenario` and `qa` defaults, those source files are updated in
place rather than publishing another default-version file. Existing historical
prompt files remain available for comparison or explicit selection.

The four stages (`scenario`, `qa`, `classification`, and `inspection`) can
still be selected independently. A convenience profile may point all stages at
one baseline, but it is never a requirement.

The prompt registry exposes:

- workspace current source for every stage;
- batch active version for every stage;
- immutable batch snapshots and existing historical prompt files;
- a diff/preview for every stage;
- JSON/text extraction mode when the bundle is used by RAG extraction;
- a save operation that can replace one stage or several stages and creates a
  new batch revision.

Prompt paths from another batch revision are never accepted directly. The
control plane copies the selected stage content into the new revision and
records one source digest per stage.

## Applying a profile change

The unified profile editor validates and publishes one profile revision. It then
computes an impact plan for every batch:

- workflow-only or prompt changes: restart the workflow/runtime;
- RAG model/profile changes: create a new revision and require restart;
- embedding model or dimension changes: require explicit index rebuild;
- storage identity changes: reject unless an adoption/rebuild operation owns it;
- secret rotation only: restart affected runtimes without changing the RAG
  revision digest.

Existing revisions remain immutable even when a workspace source file is edited.
The UI shows `current`, `behind`,
`restart required`, or `rebuild required`; it never silently changes a running
batch.

## Compatibility

Existing batches keep their current revisions. Missing fields in old manifests
use the historical defaults, so enabling the unified profile does not rewrite
old data. New batches use the workspace profile immediately after the control
plane reloads it.
