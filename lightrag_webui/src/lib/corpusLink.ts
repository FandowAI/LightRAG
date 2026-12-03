import { useBatchContext } from '@/stores/batchContext'

// Topic and case numbers are local to a workspace. Only restore the ID when
// the batch owning this link is selected. Legacy links refer to the default.
export function linkedCorpusBatch(url: URL): string | undefined {
  if (url.searchParams.get('tab') !== 'topics') return undefined
  if (url.searchParams.has('corpusBatch')) return url.searchParams.get('corpusBatch') ?? ''
  return url.searchParams.has('topic') || url.searchParams.has('case') ? '' : undefined
}

export function linkedCorpusId(kind: 'case' | 'topic') {
  const url = new URL(window.location.href)
  if ((linkedCorpusBatch(url) ?? '') !== (useBatchContext.getState().batch?.id ?? '')) return null
  const id = Number(url.searchParams.get(kind))
  return Number.isSafeInteger(id) && id > 0 ? id : null
}

export function clearForeignCorpusLink(batch: string) {
  const url = new URL(window.location.href)
  const linked = linkedCorpusBatch(url)
  if (linked === undefined || linked === batch) return
  for (const key of ['topic', 'case', 'corpusBatch']) url.searchParams.delete(key)
  window.history.replaceState(window.history.state, '', url)
}

export function corpusDetailUrl(kind: 'case' | 'topic', id: number) {
  const url = new URL(window.location.href)
  const batch = useBatchContext.getState().batch
  if (batch) url.searchParams.set('corpusBatch', batch.id)
  else url.searchParams.delete('corpusBatch')
  url.searchParams.set('tab', 'topics')
  url.searchParams.set(kind, String(id))
  url.searchParams.delete(kind === 'case' ? 'topic' : 'case')
  url.searchParams.delete('view')
  return url
}
