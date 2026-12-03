import type { ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { useBatchContext } from '@/stores/batchContext'
import { bindCorpusLink, linkedCorpusBatch } from '@/lib/corpusLink'
import { isBatchOnlyDeployment } from '@/lib/runtimeConfig'
import { useAuthStore } from '@/stores/state'
import { lastBatchStorageKey } from './batchSettings/batchSelection'

export default function CorpusBatchContent({ children }: { children: ReactNode }) {
  const { t } = useTranslation()
  const batch = useBatchContext(state => state.batch)
  const opening = useBatchContext(state => state.openingBatch)
  const username = useAuthStore(state => state.username)
  const url = new URL(window.location.href)
  const requested = linkedCorpusBatch(url) ??
    (!batch ? localStorage.getItem(lastBatchStorageKey(username)) ?? undefined : undefined)
  if (opening) return <p role="status">{t('batchWorkbench.opening')}</p>
  if (requested !== undefined && requested !== (batch?.id ?? '')) {
    if (!url.searchParams.has('tab')) url.searchParams.set('tab', 'topics')
    bindCorpusLink(url, '')
    return <div className="space-y-2">
      <p role="status">{t('cpt.waitingForBatch', { name: requested || t('batchWorkbench.legacy') })}</p>
      {!isBatchOnlyDeployment() && <a className="text-sm text-primary underline" href={url.href}>
        {t('batchWorkbench.legacy')}
      </a>}
    </div>
  }
  return <>
    <p className="text-sm">{t('cpt.importBatch', { name: batch?.name ?? t('batchWorkbench.legacy') })}</p>
    {children}
  </>
}
