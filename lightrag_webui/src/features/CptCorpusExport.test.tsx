import { afterEach, expect, spyOn, test } from 'bun:test'
import { cleanup, fireEvent, screen, waitFor } from '@testing-library/react'
import { axiosInstance } from '@/api/lightrag'
import { renderWithProviders } from '@/test/render'
import CptCorpusExport from './CptCorpusExport'

const originalAdapter = axiosInstance.defaults.adapter
const summary = { original: 1, residual: 1, rewritten: 1, pending_documents: 2, processed_documents: 4, review_required: 1 }
const endpoint = '/knowledge-conflicts/cpt'

afterEach(() => {
  cleanup()
  axiosInstance.defaults.adapter = originalAdapter
})

test.each(['paragraphs', 'documents'] as const)('downloads text-only %s JSONL and its source map from the same snapshot', async layout => {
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
    const documents = [
      { id: 'doc-a', title: '原文', text: paragraphs[0].text + '\n\n' + paragraphs[1].text, paragraph_ids: ['a', 'b'] },
      { id: 'topic-7', title: '激励方案讨论整理稿', text: paragraphs[2].text, paragraph_ids: ['c'] }
    ]
    const documentMetadata = { documents, document_manifest: [{ id: 'doc-a' }, { id: 'topic-7' }], document_snapshot_id: 'doc-v7' }
    axiosInstance.defaults.adapter = async config => {
      paths.push(config.url!)
      if (config.url === endpoint + '/export') expect(config.params?.layout).toBe(layout === 'documents' ? layout : undefined)
      const data = config.url === endpoint + '/status'
        ? { summary: { ...summary, withheld_documents: 0, limited_recall_issues: 4 }, backfill: 'partial', discovery: 'retrying' }
        : { summary: { ...summary, withheld_documents: 1, limited_recall_issues: 3 }, snapshot_id: 'v7', manifest: { topics: [7] },
          paragraphs, backfill: 'partial', discovery: 'running', ...(layout === 'documents' && documentMetadata) }
      return { status: 200, statusText: 'OK', headers: {}, config, data }
    }
    renderWithProviders(<CptCorpusExport />)
    await screen.findByText(/Pending documents 2/)
    expect(screen.getByText(/Documents with content currently withheld/).textContent).toContain('0')
    expect(screen.getByText(/reached its limit for 4 topics/).textContent).toContain('may be missing')
    expect(screen.getByText(/have been scanned/).textContent).toContain('awaiting recovery')
    expect(screen.getByText(/failed and will retry/).textContent).toContain('topic indexing')
    expect(paths).toEqual([endpoint + '/status'])
    fireEvent.click(screen.getByRole('button', { name: `Export ${layout} (.jsonl)` }))
    await screen.findByText(layout === 'documents' ? /Exported 2 documents/ : /Exported 3 paragraphs/)
    expect(screen.getByText(/were awaiting recovery when this snapshot was exported/).textContent).toContain('historical')
    expect(screen.getByText(/Documents with content withheld in this export/).textContent).toContain('1')
    expect(screen.getByText(/limited for 3 topics in this snapshot/).textContent).toContain('may be missing')
    expect((await blobs[0].text()).trimEnd().split('\n').map(line => JSON.parse(line)))
      .toEqual((layout === 'documents' ? documents : paragraphs).map(({ text }) => ({ text })))
    fireEvent.click(screen.getByRole('button', { name: /Download sources/ }))
    const name = layout === 'documents' ? 'cpt-documents-doc-v7' : 'cpt-v7'
    expect(names).toEqual([name + '.jsonl', name + '.sources.json'])
    const manifest = JSON.parse(await blobs[1].text())
    expect(manifest.snapshot_id).toBe('v7')
    if (layout === 'documents') {
      expect(manifest.documents).toEqual(documents.map(({ id, title, paragraph_ids }) => ({ id, title, paragraph_ids })))
      expect(manifest.document_manifest).toEqual(documentMetadata.document_manifest)
      expect(manifest.document_snapshot_id).toBe('doc-v7')
    }
    expect(manifest.paragraphs[2]).toEqual({ id: 'c', kind: 'rewrite', revision: 7, sources: paragraphs[2].sources })
    expect(paths).toEqual([endpoint + '/status', endpoint + '/export'])
  } finally {
    anchor.mockRestore()
    objectUrl.mockRestore()
  }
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
