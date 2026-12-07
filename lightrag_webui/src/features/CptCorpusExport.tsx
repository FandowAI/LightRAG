import { useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { isAxiosError } from 'axios'
import { axiosInstance } from '@/api/lightrag'
import Button from '@/components/ui/Button'
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/Tooltip'
import { useBatchContext } from '@/stores/batchContext'

type Counts = {
  processed_documents: number
  pending_documents: number
  withheld_documents?: number
  limited_recall_issues?: number
  pending_extraction_documents?: number
  pending_discovery_documents?: number
  pending_topics?: number
  review_required: number
  original: number | null
  residual: number | null
  rewritten: number | null
}
type CorpusStatus = {
  summary: Counts
  scope?: { data_batch_id: string | null; workspace: string }
  backfill?: 'pending' | 'running' | 'complete' | 'retrying' | 'partial'
  discovery?: 'pending' | 'running' | 'complete' | 'retrying' | 'disabled'
}
type Snapshot = CorpusStatus & {
  snapshot_id: string
  manifest: unknown
  paragraphs: ({ text: string } & Record<string, unknown>)[]
  documents?: { id: string; title: string; text: string; paragraph_ids: string[] }[]
  document_manifest?: unknown
  document_snapshot_id?: string
}
type Layout = 'paragraphs' | 'documents' | 'documents_all_sources'
const filenamePrefix: Record<Layout, string> = {
  paragraphs: 'cpt', documents: 'cpt-documents', documents_all_sources: 'cpt-documents-all-sources'
}
type Receipt = Pick<Snapshot, 'summary' | 'backfill' | 'discovery'> & {
  layout: Layout; filename: string; manifestFile: Blob; count: number
}
const route = '/knowledge-conflicts/cpt'

function download(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = name
  document.body.appendChild(anchor)
  try {
    anchor.click()
  } finally {
    anchor.remove()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }
}

function requestError(error: unknown, fallback: string) {
  if (isAxiosError(error) && typeof error.response?.data?.detail === 'string') {
    return error.response.data.detail
  }
  return error instanceof Error ? error.message : fallback
}

export default function CptCorpusExport({ refreshVersion = 0 }: { refreshVersion?: number }) {
  const { t } = useTranslation()
  const [status, setStatus] = useState<CorpusStatus | null>(null)
  const [statusError, setStatusError] = useState('')
  const [refresh, setRefresh] = useState(0)
  const [exportError, setExportError] = useState('')
  const [exporting, setExporting] = useState<Layout | null>(null)
  const [receipt, setReceipt] = useState<Receipt | null>(null)
  const exportingRequest = useRef<AbortController | null>(null)

  useEffect(() => {
    const request = new AbortController()
    axiosInstance.get<CorpusStatus>(route + '/status', { signal: request.signal })
      .then(({ data }) => {
        if (!request.signal.aborted) {
          if (!data.summary) throw new Error(t('cpt.failed'))
          setStatus(data)
          setStatusError('')
        }
      }).catch(error => {
        if (!request.signal.aborted) setStatusError(requestError(error, t('cpt.failed')))
      })
    return () => request.abort()
  }, [refresh, refreshVersion, t])
  useEffect(() => () => exportingRequest.current?.abort(), [])

  async function exportCorpus(layout: Layout) {
    if (exportingRequest.current) return
    const scope = useBatchContext.getState()
    const request = new AbortController()
    exportingRequest.current = request
    setExporting(layout)
    setReceipt(null)
    setExportError('')
    const documentLayout = layout !== 'paragraphs'
    try {
      const { data } = await axiosInstance.get<Snapshot>(route + '/export', {
        params: documentLayout ? { layout } : undefined, signal: request.signal
      })
      if (request.signal.aborted || scope.signal.aborted) return
      if (data.scope && (data.scope.data_batch_id !== (scope.batch?.id ?? null) ||
          (scope.batch && data.scope.workspace !== scope.batch.workspace))) {
        throw new Error(t('cpt.batchMismatch'))
      }
      const { paragraphs, documents, ...metadata } = data
      if (!Array.isArray(paragraphs) || !data.snapshot_id || !data.summary ||
          paragraphs.some(row => typeof row?.text !== 'string' || !row.text.trim())) {
        throw new Error(t('cpt.invalid'))
      }
      if (documentLayout && (!data.document_snapshot_id || !Array.isArray(data.document_manifest) || !Array.isArray(documents) ||
          documents.some(doc => !doc?.id || typeof doc.title !== 'string' || !Array.isArray(doc.paragraph_ids) ||
            typeof doc.text !== 'string' || !doc.text.trim()) || Boolean(documents.length) !== Boolean(paragraphs.length))) {
        throw new Error(t('cpt.invalid'))
      }
      const records = documentLayout ? documents ?? [] : paragraphs
      if (!records.length) {
        setExportError(t('cpt.empty'))
        return
      }
      const lines = records.map(({ text }) => JSON.stringify({ text }) + '\n')
      const manifest = {
        ...metadata,
        ...(documents && { documents: documents.map(({ id, title, paragraph_ids }) => ({ id, title, paragraph_ids })) }),
        paragraphs: paragraphs.map(row => {
          const source: Record<string, unknown> = { ...row }
          delete source.text
          return source
        })
      }
      const manifestFile = new Blob([JSON.stringify(manifest)], { type: 'application/json;charset=utf-8' })
      const filename = [
        filenamePrefix[layout],
        scope.batch && encodeURIComponent(scope.batch.id),
        documentLayout ? data.document_snapshot_id : data.snapshot_id
      ].filter(Boolean).join('-')
      download(new Blob(lines, { type: 'application/x-ndjson;charset=utf-8' }), filename + '.jsonl')
      setReceipt({
        layout, filename, summary: data.summary, backfill: data.backfill, discovery: data.discovery,
        count: records.length, manifestFile
      })
    } catch (error) {
      if (!request.signal.aborted) setExportError(requestError(error, t('cpt.failed')))
    } finally {
      exportingRequest.current = null
      if (!request.signal.aborted) setExporting(null)
    }
  }

  return <section aria-label={t('cpt.title')} className="space-y-3 rounded-lg border p-4">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h2 className="font-semibold">{t('cpt.title')}</h2>
      <div className="flex flex-wrap gap-2">
        <Button variant="ghost" size="sm" onClick={() => setRefresh(n => n + 1)}>{t('cpt.refresh')}</Button>
        <TooltipProvider delayDuration={300}>
          <Tooltip>
            <TooltipTrigger asChild>
              <Button size="sm" variant="outline" disabled={!!exporting} onClick={() => void exportCorpus('paragraphs')}>
                {t(exporting === 'paragraphs' ? 'cpt.exporting' : 'cpt.export')}
              </Button>
            </TooltipTrigger>
            <TooltipContent side="top" sideOffset={8} className="max-w-[min(24rem,calc(100vw-2rem))]">{t('cpt.exportParagraphsTip')}</TooltipContent>
          </Tooltip>
          <Tooltip>
            <TooltipTrigger asChild>
              <Button size="sm" disabled={!!exporting} onClick={() => void exportCorpus('documents')}>
                {t(exporting === 'documents' ? 'cpt.exporting' : 'cpt.exportDocuments')}
              </Button>
            </TooltipTrigger>
            <TooltipContent side="top" sideOffset={8} className="max-w-[min(24rem,calc(100vw-2rem))]">{t('cpt.exportDocumentsTip')}</TooltipContent>
          </Tooltip>
          <Tooltip>
            <TooltipTrigger asChild>
              <Button size="sm" variant="outline" disabled={!!exporting} onClick={() => void exportCorpus('documents_all_sources')}>
                {t(exporting === 'documents_all_sources' ? 'cpt.exporting' : 'cpt.exportDocumentsAllSources')}
              </Button>
            </TooltipTrigger>
            <TooltipContent side="top" sideOffset={8} className="max-w-[min(24rem,calc(100vw-2rem))]">{t('cpt.exportDocumentsAllSourcesTip')}</TooltipContent>
          </Tooltip>
        </TooltipProvider>
      </div>
    </div>
    <p className="text-sm text-muted-foreground">{t('cpt.layoutHint')}</p>
    {status && <p className="text-sm text-muted-foreground">{t('cpt.counts', {
      processed: status.summary.processed_documents, pending: status.summary.pending_documents, review: status.summary.review_required
    })}</p>}
    {status?.summary.withheld_documents != null && <p className="text-sm">{t('cpt.withheld', {
      count: status.summary.withheld_documents
    })}</p>}
    {(status?.summary.limited_recall_issues ?? 0) > 0 && <p className="text-sm">{t('cpt.limitedRecall', {
      count: status?.summary.limited_recall_issues
    })}</p>}
    {status && ((status.summary.pending_extraction_documents ?? 0) > 0 ||
      (status.summary.pending_discovery_documents ?? 0) > 0 || (status.summary.pending_topics ?? 0) > 0) &&
      <p className="text-sm text-muted-foreground">{t('cpt.progress', {
        documents: status.summary.pending_extraction_documents ?? 0, discovery: status.summary.pending_discovery_documents ?? 0,
        topics: status.summary.pending_topics ?? 0
      })}</p>}
    {status?.backfill && status.backfill !== 'complete' &&
      <p className="text-sm">{t(status.backfill === 'partial' ? 'cpt.backfillGaps' : 'cpt.backfill')}</p>}
    {status?.discovery && status.discovery !== 'complete' &&
      <p className="text-sm">{t('cpt.discovery.' + status.discovery)}</p>}
    {statusError && <p role="alert" className="text-sm text-destructive">{statusError}</p>}
    {exportError && <p role="alert" className="text-sm text-destructive">{exportError}</p>}
    {receipt && <div className="space-y-1 rounded-md bg-muted p-3 text-sm">
      <p role="status">{t(receipt.layout === 'paragraphs' ? 'cpt.receipt' : 'cpt.documentReceipt', {
        count: receipt.count, original: receipt.summary.original, residual: receipt.summary.residual,
        rewritten: receipt.summary.rewritten, pending: receipt.summary.pending_documents
      })}</p>
      {receipt.summary.withheld_documents != null && <p>{t('cpt.snapshotWithheld', { count: receipt.summary.withheld_documents })}</p>}
      {(receipt.summary.limited_recall_issues ?? 0) > 0 && <p>{t('cpt.snapshotRecall', { count: receipt.summary.limited_recall_issues })}</p>}
      {receipt.backfill === 'partial' ? <p>{t('cpt.snapshotGaps')}</p>
        : ((receipt.backfill && receipt.backfill !== 'complete') || (receipt.discovery && receipt.discovery !== 'complete')) &&
          <p>{t('cpt.partialSnapshot')}</p>}
      <Button variant="link" size="sm" onClick={() => download(receipt.manifestFile, receipt.filename + '.sources.json')}>
        {t('cpt.manifest')}
      </Button>
    </div>}
  </section>
}
