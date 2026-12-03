import { useState } from 'react'
import { isAxiosError } from 'axios'
import { useTranslation } from 'react-i18next'
import { axiosInstance } from '@/api/lightrag'
import type { Topic, TopicCorrection, TopicSummary } from '@/api/topicTypes'
import Button from '@/components/ui/Button'

const inputClass = 'mt-1 w-full rounded-md border border-input bg-background px-3 py-2 text-sm'

export default function TopicMembershipCorrection({ topic, choices, onCorrected, onSelect, onRefresh }: {
  topic: Topic
  choices: TopicSummary[]
  onCorrected: (result: TopicCorrection) => void
  onSelect: (id: number) => void
  onRefresh: () => void
}) {
  const { t } = useTranslation()
  const [action, setAction] = useState<'move' | 'merge'>('move')
  const [selection, setSelection] = useState<TopicSummary | undefined>()
  const [ids, setIds] = useState<number[]>([])
  const [actor, setActor] = useState('')
  const [reason, setReason] = useState('')
  const [confirmed, setConfirmed] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const targets = choices.filter(x => x.id !== topic.id && !x.merged_into)
  const target = targets.find(x => x.id === selection?.id)
  const targetChanged = !!selection && target?.revision !== selection.revision
  const amount = action === 'merge' ? topic.members.length : ids.length
  const canSubmit = target && !targetChanged && actor.trim() && reason.trim() && !busy && amount > 0 &&
    (action === 'merge' ? confirmed : amount < topic.members.length)

  async function submit() {
    if (!canSubmit || !target) return
    setBusy(true)
    setError('')
    try {
      const { data } = await axiosInstance.post<TopicCorrection>(
        '/knowledge-conflicts/topics/' + topic.id + '/correct-members',
        { action, target_topic_id: target.id, source_revision: topic.revision,
          target_revision: target.revision, ...(action === 'move' ? { claim_ids: ids } : {}),
          actor: actor.trim(), reason: reason.trim() }
      )
      onCorrected(data)
    } catch (err) {
      if (isAxiosError(err) && err.response?.status === 409) onRefresh()
      const detail = isAxiosError(err) ? err.response?.data?.detail : null
      setError(typeof detail === 'string' ? detail :
        err instanceof Error ? err.message : t('cpt.failed'))
    } finally { setBusy(false) }
  }

  return <section className="space-y-2">
    {topic.merged_into ? <div className="flex flex-wrap items-center gap-2 text-sm">
      <span>{t('cpt.correct.archived')}</span>
      <Button size="sm" variant="link" onClick={() => onSelect(topic.merged_into!)}>{t('cpt.correct.open', { id: topic.merged_into })}</Button>
    </div> : <details className="rounded-lg border p-4">
      <summary className="cursor-pointer font-semibold">{t('cpt.correct.title')}</summary>
      <form className="mt-3 space-y-3" onSubmit={e => { e.preventDefault(); void submit() }}>
        <fieldset className="space-y-3" disabled={busy}>
          <label className="block text-sm">{t('cpt.correct.operation')}
            <select value={action} className={inputClass} onChange={e => {
              setAction(e.target.value === 'merge' ? 'merge' : 'move'); setConfirmed(false); setError('')
            }}>
              <option value="move">{t('cpt.correct.move')}</option>
              <option value="merge">{t('cpt.correct.merge')}</option>
            </select>
          </label>
          <label className="block text-sm">{t('cpt.correct.target')}
            <select className={inputClass} value={selection?.id ?? 0} onChange={e => {
              setSelection(targets.find(x => x.id === Number(e.target.value))); setConfirmed(false)
            }}>
              <option value={0}>{t('cpt.correct.choose')}</option>
              {targets.map(x => <option key={x.id} value={x.id}>#{x.id} · {x.title}</option>)}
            </select>
          </label>
          {targetChanged && <p role="alert" className="text-sm text-destructive">{t('cpt.correct.stale')}
            <Button type="button" variant="link" size="sm" onClick={() => { setSelection(undefined); setConfirmed(false) }}>{t('cpt.correct.choose')}</Button>
          </p>}
          <p className="text-sm text-muted-foreground">{t('cpt.correct.newTopic')}</p>
          {action === 'move' ? <fieldset className="rounded-md border p-2 text-sm">
            <legend>{t('cpt.correct.evidence')}</legend>
            <div className="max-h-52 divide-y overflow-y-auto">
              {topic.members.map(m => <label key={m.id} className="block cursor-pointer py-2">
                <input type="checkbox" className="mr-2" checked={ids.includes(m.id)} onChange={e => {
                  setIds(old => e.target.checked ? [...old, m.id] : old.filter(id => id !== m.id))
                }} />
                <span className="whitespace-pre-wrap break-words">{m.quote}</span>
                <span className="mt-1 block break-all text-xs text-muted-foreground">#{m.id} · {m.file_path} · {m.chunk_id}</span>
              </label>)}
            </div>
            {amount > 0 && amount >= topic.members.length && <p className="py-2">{t('cpt.correct.keepOne')}</p>}
          </fieldset> : <label className="block rounded-md border p-3 text-sm">
            <input type="checkbox" checked={confirmed} disabled={!target} className="mr-2"
              onChange={e => setConfirmed(e.target.checked)} />
            {t('cpt.correct.confirm', { source: topic.title, count: amount, target: target?.title || '…' })}
          </label>}
          <label className="block text-sm">{t('cpt.correct.actor')}
            <input required className={inputClass} maxLength={256} value={actor} onChange={e => setActor(e.target.value)} />
          </label>
          <label className="block text-sm">{t('cpt.correct.reason')}
            <textarea required className={inputClass} value={reason} maxLength={2000} rows={2} onChange={e => setReason(e.target.value)} />
          </label>
        </fieldset>
        {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
        <Button size="sm" type="submit" disabled={!canSubmit}>{t(action === 'move' ? 'cpt.correct.submitMove' : 'cpt.correct.submitMerge', { count: amount })}</Button>
      </form>
    </details>}
    {!!topic.corrections?.length && <details className="rounded-lg border p-4">
      <summary className="cursor-pointer font-semibold">{t('cpt.correct.history')}</summary>
      <ul className="mt-2 divide-y text-sm">{topic.corrections.map(row => <li className="py-2" key={row.id}>
        <p>{t(row.action === 'merge' ? 'cpt.correct.merged' : 'cpt.correct.moved', {
          count: row.moved_claim_ids.length, source: row.source_topic_id, target: row.target_topic_id })}</p>
        <p className="text-muted-foreground">{row.actor} · {row.reason}</p>
        <p className="break-all text-xs text-muted-foreground">{row.moved_claim_ids.map(id => '#' + id).join(' · ')}</p>
      </li>)}</ul>
    </details>}
  </section>
}
