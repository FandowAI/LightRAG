import { afterEach, expect, spyOn, test } from 'bun:test'
import { cleanup, fireEvent, screen, waitFor } from '@testing-library/react'
import { axiosInstance } from '@/api/lightrag'
import { renderWithProviders } from '@/test/render'
import CptCorpusExport from './CptCorpusExport'
import { useBatchContext } from '@/stores/batchContext'
import { batchSettingsFixture } from '@/test/batchControl'

const originalAdapter = axiosInstance.defaults.adapter
const summary = { original: 1, residual: 1, rewritten: 1, pending_documents: 2, processed_documents: 4, review_required: 1 }
const endpoint = '/knowledge-conflicts/cpt'

afterEach(() => {
  cleanup()
  axiosInstance.defaults.adapter = originalAdapter
  useBatchContext.getState().select(null)
})

test.each([
  ['paragraphs', null], ['documents', null], ['documents_all_sources', null],
  ['paragraphs', 'batch-a'], ['documents', 'batch-b'], ['documents_all_sources', 'batch-c']
] as const)('downloads text-only %s JSONL and source map for %s from the same snapshot', async (layout, batchId) => {
  const documentLayout = layout !== 'paragraphs'
  const allSources = layout === 'documents_all_sources'
  const batch = batchId ? batchSettingsFixture(batchId).batch : null
  useBatchContext.getState().select(batch)
  const path = batch ? '/data-batches/' + batch.id + '/api' + endpoint : endpoint
  const scope = batch && { data_batch_id: batch.id, workspace: batch.workspace }
  const paths: string[] = []
  const blobs: Blob[] = []
  const names: string[] = []
  const objectUrl = spyOn(URL, 'createObjectURL').mockImplementation(blob => {
    blobs.push(blob as Blob)
    return 'blob:export-' + blobs.length
  })
  const anchor = spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
    names.push(this.download)
  })
  try {
    const paragraphs = [
      { id: 'a', kind: 'original', text: '  保留原文。\n第二行。', sources: [{ chunk_id: 'a' }] },
      { id: 'b', kind: 'residual', text: '混合块的剩余原文。', sources: [{ chunk_id: 'b' }] },
      { id: 'c', kind: 'rewrite', text: '讨论与表决。', revision: 7, sources: [{ chunk_id: 'a' }, { chunk_id: 'c' }] }
    ]
    const documents = allSources ? [
      { id: 'doc-a', title: '原文一', text: [paragraphs[2].text, paragraphs[0].text, paragraphs[2].text].join('\n\n'), paragraph_ids: ['c', 'a', 'c'] },
      { id: 'doc-b', title: '原文二', text: [paragraphs[1].text, paragraphs[2].text].join('\n\n'), paragraph_ids: ['b', 'c'] }
    ] : [
      { id: 'doc-a', title: '原文', text: paragraphs[0].text + '\n\n' + paragraphs[1].text, paragraph_ids: ['a', 'b'] },
      { id: 'topic-7', title: '激励方案讨论整理稿', text: paragraphs[2].text, paragraph_ids: ['c'] }
    ]
    const documentMetadata = {
      documents,
      document_manifest: documents.map(doc => ({
        id: doc.id,
        paragraph_ranges: doc.paragraph_ids.map((id, ix) => ({
          paragraph_id: id, ...(allSources && { anchor_source: { chunk_id: doc.id + '-' + ix } })
        }))
      })),
      document_snapshot_id: 'doc-v7'
    }
    axiosInstance.defaults.adapter = async config => {
      paths.push(config.url!)
      if (config.url === path + '/export') expect(config.params?.layout).toBe(documentLayout ? layout : undefined)
      const data = config.url === path + '/status'
        ? { summary: { ...summary, withheld_documents: 0, limited_recall_issues: 4 }, backfill: 'partial', discovery: 'retrying' }
        : { summary: { ...summary, withheld_documents: 1, limited_recall_issues: 3 }, snapshot_id: 'v7',
          ...(scope && { scope }), manifest: { topics: [7], ...(scope && { scope }) },
          paragraphs, backfill: 'partial', discovery: 'running', ...(documentLayout && documentMetadata) }
      return { status: 200, statusText: 'OK', headers: {}, config, data }
    }
    renderWithProviders(<CptCorpusExport />)
    await screen.findByText(/Pending documents 2/)
    expect(screen.getByText(/Documents with content currently withheld/).textContent).toContain('0')
    expect(screen.getByText(/reached its limit for 4 topics/).textContent).toContain('may be missing')
    expect(screen.getByText(/have been scanned/).textContent).toContain('awaiting recovery')
    expect(screen.getByText(/failed and will retry/).textContent).toContain('topic indexing')
    expect(paths).toEqual([path + '/status'])
    const buttonName = {
      paragraphs: 'Export paragraphs (.jsonl)',
      documents: 'Export each rewrite once (.jsonl)',
      documents_all_sources: 'Export at every source (.jsonl)'
    }[layout]
    fireEvent.click(screen.getByRole('button', { name: buttonName }))
    await screen.findByText(documentLayout ? /Exported 2 documents/ : /Exported 3 paragraphs/)
    expect(screen.getByText(/were awaiting recovery when this snapshot was exported/).textContent).toContain('historical')
    expect(screen.getByText(/Documents with content withheld in this export/).textContent).toContain('1')
    expect(screen.getByText(/limited for 3 topics in this snapshot/).textContent).toContain('may be missing')
    expect((await blobs[0].text()).trimEnd().split('\n').map(line => JSON.parse(line)))
      .toEqual((documentLayout ? documents : paragraphs).map(({ text }) => ({ text })))
    fireEvent.click(screen.getByRole('button', { name: /Download sources/ }))
    const prefix = { paragraphs: 'cpt', documents: 'cpt-documents', documents_all_sources: 'cpt-documents-all-sources' }[layout]
    const name = [prefix, batchId, documentLayout ? 'doc-v7' : 'v7'].filter(Boolean).join('-')
    expect(names).toEqual([name + '.jsonl', name + '.sources.json'])
    const manifest = JSON.parse(await blobs[1].text())
    expect(manifest.snapshot_id).toBe('v7')
    if (scope) {
      expect(manifest.scope).toEqual(scope)
      expect(manifest.manifest.scope).toEqual(scope)
    }
    if (documentLayout) {
      expect(manifest.documents).toEqual(documents.map(({ id, title, paragraph_ids }) => ({ id, title, paragraph_ids })))
      expect(manifest.document_manifest).toEqual(documentMetadata.document_manifest)
      expect(manifest.document_snapshot_id).toBe('doc-v7')
    }
    expect(manifest.paragraphs[2]).toEqual({ id: 'c', kind: 'rewrite', revision: 7, sources: paragraphs[2].sources })
    expect(paths).toEqual([path + '/status', path + '/export'])
  } finally {
    anchor.mockRestore()
    objectUrl.mockRestore()
  }
})

test('blocks a mismatched batch receipt before creating a download', async () => {
  const batch = batchSettingsFixture('batch-a').batch
  useBatchContext.getState().select(batch)
  const anchor = spyOn(HTMLAnchorElement.prototype, 'click')
  try {
    axiosInstance.defaults.adapter = async config => ({
      status: 200, statusText: 'OK', headers: {}, config,
      data: config.url?.endsWith('/status') ? { summary } : {
        scope: { data_batch_id: 'batch-b', workspace: 'batch-b-workspace' },
        snapshot_id: 'v7', summary, paragraphs: [{ text: 'Other batch' }]
      }
    })
    renderWithProviders(<CptCorpusExport />)
    fireEvent.click(screen.getByRole('button', { name: 'Export paragraphs (.jsonl)' }))
    expect((await screen.findByRole('alert')).textContent).toContain('another batch')
    expect(anchor).not.toHaveBeenCalled()
  } finally { anchor.mockRestore() }
})

test('empty snapshot explains why there is no download', async () => {
  const anchor = spyOn(HTMLAnchorElement.prototype, 'click')
  try {
    axiosInstance.defaults.adapter = async config => ({
      status: 200, statusText: 'OK', headers: {}, config,
      data: config.url === endpoint + '/status' ? { summary } :
        { summary, snapshot_id: 'empty', manifest: {}, paragraphs: [] }
    })
    renderWithProviders(<CptCorpusExport />)
    fireEvent.click(screen.getByRole('button', { name: 'Export paragraphs (.jsonl)' }))
    await waitFor(() => expect(screen.getByRole('alert').textContent).toContain('no paragraphs'))
    expect(anchor).not.toHaveBeenCalled()
    expect(screen.queryAllByRole('button', { name: /Download sources/ })).toHaveLength(0)
  } finally {
    anchor.mockRestore()
  }
})
