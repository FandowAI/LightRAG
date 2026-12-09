import { useCallback, useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import Button from '@/components/ui/Button'
import Input from '@/components/ui/Input'
import { backendBaseUrl } from '@/lib/constants'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/Dialog'
import { requestId, type BatchClient, type BatchModelOptions, type BatchRecord } from '@/api/batchControl'
import { useBatchContext } from '@/stores/batchContext'
import { useAuthStore } from '@/stores/state'
import { isBatchOnlyDeployment } from '@/lib/runtimeConfig'
import { bindCorpusLink, linkedCorpusBatch } from '@/lib/corpusLink'
import { findRememberedBatch, lastBatchStorageKey } from './batchSelection'

const embeddingLocations: Record<string, string> = {
  'workspace-embedding-v1': 'H200',
  'windows-embedding-v1': '5060',
  'windows-embedding-fp8-v2': '5060_v2'
}
const rerankerLocations: Record<string, string> = {
  '': 'H200',
  'windows-reranker-v1': '5060',
  'windows-reranker-cpu-v2': '5060 CPU'
}

export default function BatchWorkbenchSelector({ client }: { client: BatchClient }) {
  const { t } = useTranslation()
  const selected = useBatchContext((state) => state.batch)
  const username = useAuthStore((state) => state.username)
  const [batches, setBatches] = useState<BatchRecord[] | null>(null)
  const [error, setError] = useState('')
  const opening = useBatchContext(state => state.openingBatch !== null)
  const [creating, setCreating] = useState(false)
  const [dialog, setDialog] = useState(false)
  const [name, setName] = useState('')
  const [models, setModels] = useState<BatchModelOptions | null>(null)
  const [modelError, setModelError] = useState('')
  const [embedding, setEmbedding] = useState('')
  const [reranker, setReranker] = useState('')
  const entry = useRef<AbortController | null>(null)
  const attempt = useRef<{ fingerprint: string; id: string } | null>(null)
  const restoredStorageKey = useRef<string | null>(null)

  const storageKey = lastBatchStorageKey(username)

  const open = useCallback(async (batch: BatchRecord | null) => {
    entry.current?.abort()
    const controller = new AbortController()
    entry.current = controller
    if (!batch) {
      const url = new URL(window.location.href)
      bindCorpusLink(url, '')
      window.history.replaceState(window.history.state, '', url)
      localStorage.removeItem(storageKey)
      useBatchContext.getState().select(null)
      return
    }
    useBatchContext.setState({ openingBatch: batch.id })
    setError('')
    try {
      await client.workbenchHealth(batch.id, controller.signal)
      if (!controller.signal.aborted) {
        const url = new URL(window.location.href)
        bindCorpusLink(url, batch.id)
        window.history.replaceState(window.history.state, '', url)
        localStorage.setItem(storageKey, batch.id)
        useBatchContext.getState().select(batch)
      }
    } catch (failure) {
      if (!controller.signal.aborted) setError(String(failure))
    } finally {
      if (!controller.signal.aborted) useBatchContext.setState({ openingBatch: null })
    }
  }, [client, storageKey])

  useEffect(() => {
    const controller = new AbortController()
    void client.list(controller.signal).then((result) => {
      if (!controller.signal.aborted) { setBatches(result.items); setError('') }
    }).catch((failure) => {
      if (!controller.signal.aborted) {
        setBatches(null)
        setError(failure.status === 404 ? '' : String(failure))
      }
    })
    return () => {
      controller.abort()
      entry.current?.abort()
      useBatchContext.setState({ openingBatch: null })
    }
  }, [client])

  useEffect(() => {
    if (selected || restoredStorageKey.current === storageKey || !batches) return
    restoredStorageKey.current = storageKey
    const linkedBatch = linkedCorpusBatch(new URL(window.location.href))
    const rememberedId = linkedBatch ?? localStorage.getItem(storageKey)
    if (!rememberedId) return
    const remembered = findRememberedBatch(batches, rememberedId)
    if (!remembered) {
      if (linkedBatch === undefined) {
        localStorage.removeItem(storageKey)
        useBatchContext.getState().select(null)
      }
      return
    }
    // Opening a remembered batch is an external health-check side effect; the
    // callback selects the batch only after that check succeeds.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void open(remembered)
  }, [batches, open, selected, storageKey])
  function showCreate() {
    setDialog(true)
    setModels(null)
    setModelError('')
    setEmbedding('')
    setReranker('')
    const controller = new AbortController()
    entry.current?.abort()
    entry.current = controller
    void client.modelOptions(controller.signal).then((options) => {
      if (controller.signal.aborted) return
      setModels(options)
      setEmbedding((options.embedding.find(option => option.default) ?? options.embedding[0])?.id ?? '')
      setReranker(options.reranker[0]?.id ?? '')
    }).catch((failure) => {
      if (!controller.signal.aborted) setModelError(String(failure))
    })
  }

  async function create() {
    const value = name.trim()
    if (!value || !embedding || creating) return
    const selection = { embedding_profile: embedding, ...(reranker ? { reranker_profile: reranker } : {}) }
    const fingerprint = JSON.stringify([value, embedding, reranker])
    if (attempt.current?.fingerprint !== fingerprint) attempt.current = { fingerprint, id: requestId() }
    const controller = new AbortController()
    entry.current?.abort()
    entry.current = controller
    setCreating(true); setError('')
    try {
      const batch = await client.create(value, attempt.current.id, undefined, selection)
      if (controller.signal.aborted) return
      setBatches((items) => [...(items ?? []).filter((item) => item.id !== batch.id), batch])
      attempt.current = null; setName(''); setDialog(false)
      await open(batch)
    } catch (failure) {
      if (!controller.signal.aborted) setError(String(failure))
    } finally { if (!controller.signal.aborted || !attempt.current) setCreating(false) }
  }
  if (!batches && !error) return null
  return <section aria-label={t('batchWorkbench.context')} className="border-b px-4 py-2 text-sm">
    <div className="flex flex-wrap items-center gap-3">
      <label className="flex items-center gap-2">{t('batchWorkbench.current')}
        <select aria-label={t('batchWorkbench.current')} value={selected?.id ?? ''} disabled={opening || creating} onChange={(event) => void open(batches?.find((item) => item.id === event.target.value) ?? null)} className="bg-background rounded-md border p-1">
          <option value="">{t(isBatchOnlyDeployment() ? 'batchWorkbench.choose' : 'batchWorkbench.legacy')}</option>
          {batches?.map((batch) => <option key={batch.id} value={batch.id}>{batch.name}</option>)}
        </select>
      </label>
      {batches && <>
        <Button size="sm" variant="outline" disabled={opening || creating} onClick={showCreate}>{t('batchSettings.create')}</Button>
        <a className="font-medium text-primary underline-offset-4 hover:underline" href={`${backendBaseUrl}/batch-settings/`}>{t('batchWorkbench.manage')}</a>
      </>}
      {opening && <span role="status">{t('batchWorkbench.opening')}</span>}
    </div>
    {error && <p role="alert" className="mt-2 text-destructive">{error}</p>}
    <Dialog open={dialog} onOpenChange={(value) => { if (!creating) setDialog(value) }}>
      <DialogContent>
        <DialogHeader><DialogTitle>{t('batchSettings.create')}</DialogTitle><DialogDescription>{t('batchWorkbench.createHint')}</DialogDescription></DialogHeader>
        <form className="space-y-3" onSubmit={(event) => { event.preventDefault(); void create() }}>
          <label className="block space-y-1">{t('batchSettings.newName')}<Input aria-label={t('batchSettings.newName')} value={name} onChange={(event) => setName(event.target.value)} required maxLength={200} disabled={creating} /></label>
          {modelError && <p role="alert" className="text-destructive">{modelError}</p>}
          {!models && !modelError && <p role="status">{t('batchWorkbench.loadingModels')}</p>}
          {models && <>
            <label className="block space-y-1">Embedding
              <select className="bg-background block w-full rounded-md border p-2" aria-label="Embedding" value={embedding} disabled={creating} onChange={event => setEmbedding(event.target.value)}>
                {models.embedding.map(option => <option key={option.id} value={option.id}>
                  {[option.model, t('batchWorkbench.dimensions', { count: option.dimensions }), embeddingLocations[option.id]].filter(Boolean).join(' · ')}
                </option>)}
              </select>
            </label>
            <label className="block space-y-1">Reranker
              <select className="bg-background block w-full rounded-md border p-2" aria-label="Reranker" value={reranker} disabled={creating} onChange={event => setReranker(event.target.value)}>
                {models.reranker.map(option => <option key={option.id} value={option.id}>
                  {[option.model, rerankerLocations[option.id]].filter(Boolean).join(' · ') || t('batchWorkbench.defaultModel')}
                </option>)}
              </select>
            </label>
            {!models.embedding.length && <p role="alert">{t('batchWorkbench.noEmbedding')}</p>}
          </>}
          <Button type="submit" disabled={creating || !name.trim() || !embedding}>{t(creating ? 'batchWorkbench.submitting' : 'batchSettings.create')}</Button>
        </form>
      </DialogContent>
    </Dialog>
  </section>
}
