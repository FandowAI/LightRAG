import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { axiosInstance } from '@/api/lightrag'
import Button from '@/components/ui/Button'

type Review = {
  id: number
  claim: { id: number; quote: string; doc_id: string; chunk_id: string; file_path: string }
  reason: string
  candidates: { id: number; title: string }[]
}

const route = '/knowledge-conflicts/issue-reviews'
const pageSize = 20

export default function IssueMembershipReviews({ onReviewed }: { onReviewed: () => void }) {
  const { t } = useTranslation()
  const [expanded, setExpanded] = useState(false)
  const [offset, setOffset] = useState(0)
  const [refresh, setRefresh] = useState(0)
  const [rows, setRows] = useState<Review[]>([])
  const [loading, setLoading] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  useEffect(() => {
    if (!expanded) return
    const controller = new AbortController()
    axiosInstance.get<Review[]>(route, {
      params: { limit: pageSize + 1, offset }, signal: controller.signal
    }).then(({ data }) => {
      if (controller.signal.aborted) return
      if (!data.length && offset > 0) {
        setOffset(n => Math.max(0, n - pageSize))
        return
      }
      setRows(data)
      setLoading(false)
    }).catch(cause => {
      if (!controller.signal.aborted) {
        setRows([])
        setError(cause instanceof Error ? cause.message : t('cpt.failed'))
        setLoading(false)
      }
    })
    return () => controller.abort()
  }, [expanded, offset, refresh, t])

  function readPage(nextOffset: number) {
    setLoading(true)
    setError('')
    setOffset(nextOffset)
    setRefresh(n => n + 1)
  }

  async function decide(id: number, issueId: number | null) {
    setBusy(true)
    setNotice('')
    setError('')
    try {
      await axiosInstance.post(route + '/' + id + '/decision', { issue_id: issueId })
      setRows(current => current.filter(item => item.id !== id))
      setNotice(t(issueId === null ? 'cpt.review.kept' : 'cpt.review.linked'))
      readPage(offset)
      onReviewed()
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : t('cpt.failed'))
    } finally {
      setBusy(false)
    }
  }

  return <section className="rounded-lg border p-4">
    <button type="button" className="font-semibold hover:underline" aria-expanded={expanded}
      disabled={busy} onClick={() => {
        if (!expanded) readPage(offset)
        setExpanded(open => !open)
      }}>{expanded ? '▾ ' : '▸ '}{t('cpt.review.title')}</button>
    {expanded && <div className="mt-3 space-y-3">
      {notice && <p role="status" className="text-sm">{notice}</p>}
      {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
      {loading && <p role="status" className="text-sm">{t('cpt.review.loading')}</p>}
      {!loading && !error && !rows.length && <p className="text-sm text-muted-foreground">{t('cpt.review.empty')}</p>}
      {rows.slice(0, pageSize).map(row => <article key={row.id} className="space-y-2 rounded-md border p-3">
        <blockquote className="whitespace-pre-wrap break-words border-l-2 pl-3">{row.claim.quote}</blockquote>
        <p className="break-all text-xs text-muted-foreground">{row.claim.file_path} · {row.claim.chunk_id}</p>
        {row.reason && <p className="text-sm">{row.reason}</p>}
        <div className="flex flex-wrap gap-2">
          {row.candidates.map(candidate => <Button key={candidate.id} size="sm" variant="outline" disabled={busy || loading}
            onClick={() => void decide(row.id, candidate.id)}>{t('cpt.review.assign', { topic: candidate.title })}</Button>)}
          <Button size="sm" variant="ghost" disabled={busy || loading}
            onClick={() => void decide(row.id, null)}>{t('cpt.review.separate')}</Button>
        </div>
      </article>)}
      <div className="flex flex-wrap gap-2">
        {offset > 0 && <Button variant="outline" size="sm" disabled={loading || busy}
          onClick={() => readPage(Math.max(0, offset - pageSize))}>{t('cpt.review.prev')}</Button>}
        {rows.length > pageSize && <Button variant="outline" size="sm" disabled={loading || busy}
          onClick={() => readPage(offset + pageSize)}>{t('cpt.review.next')}</Button>}
        <Button variant="ghost" size="sm" disabled={loading || busy}
          onClick={() => readPage(offset)}>{t('cpt.review.refresh')}</Button>
      </div>
    </div>}
  </section>
}
