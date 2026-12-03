import { useEffect, useRef, useState } from 'react'
import { isAxiosError } from 'axios'
import { useTranslation } from 'react-i18next'
import Button from '@/components/ui/Button'
import { axiosInstance } from '@/api/lightrag'
import { corpusDetailUrl, linkedCorpusId } from '@/lib/corpusLink'
import type { Topic, TopicClaim, TopicSummary } from '@/api/topicTypes'
import TopicReportReview, { Source, VersionHistory } from './TopicReportReview'
import CptCorpusExport from './CptCorpusExport'
import IssueMembershipReviews from './IssueMembershipReviews'
import TopicMembershipCorrection from './TopicMembershipCorrection'

const base = '/knowledge-conflicts/topics'
const topicsPerPage = 8
const input = 'rounded-md border border-input bg-background px-3 py-2 text-sm'
const panel = 'space-y-3 rounded-lg border p-4'
function message(e: unknown) {
  if (isAxiosError(e)) {
    if (e.response?.status === 409 && /changed|revision/i.test(e.response?.data?.detail || '')) return '材料或稿件版本已更新，请先刷新议题再重试。'
    if (typeof e.response?.data?.detail === 'string') return e.response.data.detail
  }
  return e instanceof Error ? e.message : '请求失败，请重试。'
}

function EvidencePicker({ topic, onSave, busy }: { topic: Topic; busy: boolean; onSave: (ids: number[]) => void }) {
  const [members, setMembers] = useState<TopicClaim[]>(topic.members)
  const [query, setQuery] = useState('')
  const [found, setFound] = useState<TopicClaim[] | null>(null)
  const [error, setError] = useState('')
  const [searching, setSearching] = useState(false)
  const changed = members.length !== topic.members.length || members.some(row => !topic.members.some(old => old.id === row.id))
  const shown = new Map([...topic.members, ...members, ...(found ?? [])].map(row => [row.id, row]))
  async function search() {
    setSearching(true); setError('')
    try {
      const result = await axiosInstance.get<TopicClaim[]>(base + '/' + topic.id + '/candidates', { params: { q: query.trim() } })
      setFound(result.data)
    } catch (e) { setError(message(e)) }
    finally { setSearching(false) }
  }
  return <details className={panel} open={topic.members.length === 0 || undefined}>
    <summary className="cursor-pointer font-semibold">议题材料（{topic.members.length} 条原文）</summary>
    <form className="flex flex-wrap gap-2" onSubmit={e => { e.preventDefault(); void search() }}>
      <input className={input + ' grow'} aria-label="材料关键词" maxLength={512} placeholder="制度名、历史叫法或关键词" value={query} onChange={e => setQuery(e.target.value)} />
      <Button size="sm" variant="outline" type="submit" disabled={searching || busy}>{searching ? '正在查找…' : '查找相关材料'}</Button>
    </form>
    {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
    {found?.length === 0 && <p className="text-sm text-muted-foreground">此检索没有返回候选材料。</p>}
    <div className="max-h-[28rem] divide-y overflow-y-auto">
      {[...shown.values()].map(claim => <label key={claim.id} className="block space-y-1 py-2">
        <span className="text-sm font-medium"><input className="mr-2" type="checkbox" checked={members.some(row => row.id === claim.id)}
          onChange={e => setMembers(rows => e.target.checked ? [...rows, claim] : rows.filter(row => row.id !== claim.id))} />
          #{claim.id} · {claim.subject} · {claim.predicate}</span><Source claim={claim} />
      </label>)}
    </div>
    {members.length > 100 && <p role="alert" className="text-sm text-destructive">每个议题最多选择 100 条材料。</p>}
    <Button size="sm" disabled={busy || !changed || members.length > 100} onClick={() => onSave(members.map(row => row.id))}>保存材料选择（{members.length}）</Button>
  </details>
}

function RetrievalStatus({ topic }: { topic: Topic }) {
  const { t } = useTranslation()
  const version = topic.history.find(row => row.valid)
  let text = ''
  if (version && topic.published_valid) {
    if (version.origin === 'ai') text = `AI 已自动保存第 ${version.revision} 版整理稿，普通检索已使用此版。`
    else if (version.origin === 'existing') text = `已启用第 ${version.revision} 版整理稿，普通检索正在使用此版。`
    else text = `第 ${version.revision} 版整理稿已用于普通检索，由${version.actor}保存。`
    if (topic.draft && topic.revision !== version.revision) text += ' 下方是更新的草稿。'
  } else if (topic.published) {
    text = '材料已变更，上一版整理稿已停用。新稿通过引文校验后将自动替换原文块。'
  } else if (topic.draft) {
    text = '此稿尚未用于普通检索，对应原文块已隐藏。可点击「重新整理」自动启用新稿，或在下方保存人工版本。'
  }
  const status = topic.verification_status
  return <div className="space-y-2 text-sm">
    {text && <p className="rounded-md border px-3 py-2">{text}</p>}
    {status && <p className={status === 'needs_review' ? 'font-medium' : 'text-muted-foreground'}>
      {t('cpt.verification.' + status)}
    </p>}
    {topic.dirty && topic.published_valid && version && <section className="rounded-md bg-muted p-3">
      <h3 className="font-semibold">{t('cpt.previous', { revision: version.revision })}</h3>
      <p className="mt-2 whitespace-pre-wrap break-words leading-relaxed">{version.report.sentences.map(row => row.text).join('')}</p>
    </section>}
  </div>
}

function TopicDetail({ id, refreshVersion, topics, onCorrected, onSelect }: {
  id: number; refreshVersion: number; topics: TopicSummary[]
  onCorrected: () => void; onSelect: (id: number) => void
}) {
  const { t } = useTranslation()
  const [topic, setTopic] = useState<Topic | null>(null)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [refresh, setRefresh] = useState(0)
  const [readVersion, setReadVersion] = useState(0)
  const url = base + '/' + id
  useEffect(() => {
    const abort = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    async function read() {
      try {
        const { data } = await axiosInstance.get<Topic>(url, { signal: abort.signal })
        if (abort.signal.aborted) return
        setTopic(data); setError('')
        if (data.generation_status === 'queued' || data.generation_status === 'running') timer = setTimeout(read, 3500)
      } catch (e) { if (!abort.signal.aborted) setError(message(e)) }
    }
    void read()
    return () => { abort.abort(); clearTimeout(timer) }
  }, [url, refresh, refreshVersion])
  async function update(action: 'generate' | 'members' | 'publish', payload: unknown) {
    if (!topic || submitting) return
    setSubmitting(true); setNotice(''); setError('')
    try {
      const method = action === 'members' ? 'put' : 'post'
      const { data } = await axiosInstance.request<Topic>({ method, url: url + '/' + action, data: payload })
      setTopic(data)
      setReadVersion(n => n + 1)
      if (action === 'publish') setNotice('人工版本已保存，可用于普通检索。')
      if (action === 'members') setNotice('材料选择已保存。')
      setRefresh(n => n + 1)
    } catch (e) { setError(message(e)) }
    finally { setSubmitting(false) }
  }
  const running = topic?.generation_status === 'running' || topic?.generation_status === 'queued'
  return <section className="min-w-0 space-y-4">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h2 className="text-lg font-semibold">{topic?.title || '议题详情'}</h2>
      <Button size="sm" variant="ghost" disabled={submitting} onClick={() => setRefresh(n => n + 1)}>刷新议题</Button>
    </div>
    {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
    {notice && <p role="status" className="rounded-md bg-muted px-3 py-2 text-sm">{notice}</p>}
    {!topic && !error && <p role="status">正在读取材料和稿件…</p>}
    {topic && <>
      {!topic.merged_into && <><RetrievalStatus topic={topic} />
        {topic.draft && !topic.dirty && <TopicReportReview key={topic.revision + '-' + readVersion} topic={topic} draft={topic.draft} busy={submitting || running}
          onPublish={(report, actor, approveCurrent) => void update('publish', { revision: topic.revision, report, actor, approve_current: approveCurrent })} />}
        <div className="flex flex-wrap items-center gap-3">
          <Button size="sm" variant="outline" disabled={submitting || running || !topic.members.length}
            onClick={() => void update('generate', { revision: topic.revision })}>
            {topic.generation_status === 'failed' ? '重试整理' : topic.draft ? '重新整理' : '生成整理稿'}</Button>
          {running && <p role="status" className="text-sm">{topic.generation_status === 'queued' ? '整理稿已排队。' : '正在整理讨论内容，核对引文后会自动保存整理稿，供普通检索使用。'}</p>}
          {topic.generation_status === 'failed' && <p role="alert" className="text-sm text-destructive">{topic.error || '生成失败，请重试。'}</p>}
          {!running && topic.dirty && <p className="text-sm text-muted-foreground">材料已变更，等待重新整理。</p>}
        </div>
        <EvidencePicker key={'evidence-' + topic.revision} topic={topic} busy={submitting}
          onSave={ids => void update('members', { revision: topic.revision, claim_ids: ids })} /></>}
      <TopicMembershipCorrection key={'correction-' + topic.revision} topic={topic} choices={topics}
        onSelect={onSelect} onRefresh={onCorrected} onCorrected={result => {
          setNotice(t(result.action === 'merge' ? 'cpt.correct.merged' : 'cpt.correct.moved', {
            count: result.moved_claim_ids.length, source: result.source_topic_id, target: result.target_topic_id
          }))
          onCorrected()
        }} />
      <VersionHistory topic={topic} />
    </>}
  </section>
}

export default function KnowledgeTopicHistory() {
  const { t } = useTranslation()
  const [caseId, setCaseId] = useState(() => linkedCorpusId('case'))
  const [selected, setSelected] = useState(() => linkedCorpusId('topic'))
  const [topics, setTopics] = useState<TopicSummary[]>([])
  const [onlyDisagreements, setOnlyDisagreements] = useState(false)
  const [browsingPage, setBrowsingPage] = useState<number | null>(null)
  const disagreements = topics.filter(row => row.focus_kind === '观点分歧' || row.focus_kind === '制度或版本冲突')
  const filteredTopics = onlyDisagreements ? disagreements : topics
  const selectedIndex = Math.max(0, filteredTopics.findIndex(row => row.id === selected))
  const totalPages = Math.max(1, Math.ceil(filteredTopics.length / topicsPerPage))
  const page = Math.min(browsingPage ?? Math.floor(selectedIndex / topicsPerPage) + 1, totalPages)
  const firstTopic = (page - 1) * topicsPerPage
  const visibleTopics = filteredTopics.slice(firstTopic, firstTopic + topicsPerPage)
  const [title, setTitle] = useState('')
  const touched = useRef(false)
  const [error, setError] = useState('')
  const [creating, setCreating] = useState(false)
  const [discoveryWarning, setDiscoveryWarning] = useState('')
  const [loading, setLoading] = useState(true)
  const [refresh, setRefresh] = useState(0)
  useEffect(() => {
    const abort = new AbortController()
    axiosInstance.get<TopicSummary[]>(base, { signal: abort.signal }).then(({ data }) => {
      if (!abort.signal.aborted) {
        setTopics(data)
        if (!caseId) setSelected(id => id ?? data[0]?.id ?? null)
      }
    }).catch(e => { if (!abort.signal.aborted) setError(message(e)) })
      .finally(() => { if (!abort.signal.aborted) setLoading(false) })
    return () => abort.abort()
  }, [caseId, refresh])
  useEffect(() => {
    if (!caseId) return
    const abort = new AbortController()
    axiosInstance.get('/knowledge-conflicts/cases/' + caseId, { signal: abort.signal }).then(({ data }) => {
      if (!abort.signal.aborted && !touched.current) setTitle(data.left.subject + ' · ' + data.left.predicate)
    }).catch(e => { if (!abort.signal.aborted) setError(message(e)) })
    return () => abort.abort()
  }, [caseId])
  function select(id: number) {
    setBrowsingPage(null)
    if (onlyDisagreements && !disagreements.some(row => row.id === id)) setOnlyDisagreements(false)
    const url = corpusDetailUrl('topic', id)
    window.history.replaceState(window.history.state, '', url)
    setCaseId(null); setSelected(id); setTitle(''); setError(''); setDiscoveryWarning('')
  }
  async function create() {
    if (!title.trim()) return
    setCreating(true); setError('')
    try {
      const { data } = await axiosInstance.post<Topic & { discovery_warning?: string }>(base, { title: title.trim(), ...(caseId ? { case_id: caseId } : {}) })
      setTopics(rows => [data, ...rows.filter(row => row.id !== data.id)])
      select(data.id); setRefresh(n => n + 1)
      setDiscoveryWarning(data.discovery_warning || '')
    } catch (e) { setError(message(e)) }
    finally { setCreating(false) }
  }
  return <section aria-label={t('cpt.topicSection')} className="space-y-5">
    <p className="text-sm leading-relaxed text-muted-foreground">从议题列表选一个问题，先读「整理后的段落」，了解各次会议怎么说。想查某句话的出处，展开「核对主张和逐句原文」。需要下载训练文本时，用下方的 CPT 导出。</p>
    <CptCorpusExport refreshVersion={refresh} />
    <IssueMembershipReviews onReviewed={() => setRefresh(n => n + 1)} />
    <div className="grid items-start gap-5 lg:grid-cols-[minmax(240px,26%)_minmax(0,1fr)]">
      <aside className={'space-y-3 lg:order-none ' + (selected ? 'order-last' : '')}>
        <form className={panel} onSubmit={e => { e.preventDefault(); void create() }}>
          <label className="block text-sm font-medium">{caseId ? '从案件 #' + caseId + ' 创建议题' : '新建议题'}
            <input className={input + ' mt-2 w-full'} required maxLength={256} placeholder="例如：长短期激励方式的选择"
              value={title} onChange={e => { touched.current = true; setTitle(e.target.value) }} /></label>
          <Button size="sm" disabled={creating || !title.trim()} type="submit">{creating ? '正在创建…' : '创建议题'}</Button>
        </form>
        {error && <div role="alert" className="text-sm text-destructive">{error} <Button variant="link" onClick={() => { setError(''); setRefresh(n => n + 1) }}>刷新列表</Button></div>}
        <nav aria-label="议题列表" className="overflow-hidden rounded-lg border">
          <div className="space-y-2 border-b p-3">
            <h3 className="text-sm font-semibold">{t('cpt.topicList')}</h3>
            <div className="flex flex-wrap gap-1">
              <Button size="sm" variant={onlyDisagreements ? 'outline' : 'secondary'} aria-pressed={!onlyDisagreements}
                onClick={() => { setOnlyDisagreements(false); setBrowsingPage(null) }}>{t('cpt.allTopics', { count: topics.length })}</Button>
              <Button size="sm" variant={onlyDisagreements ? 'secondary' : 'outline'} aria-pressed={onlyDisagreements}
                onClick={() => { setOnlyDisagreements(true); setBrowsingPage(null) }}>{t('cpt.disagreements', { count: disagreements.length })}</Button>
            </div>
            {onlyDisagreements && <p className="text-xs leading-relaxed text-muted-foreground">{t('cpt.disagreementScope')}</p>}
          </div>
          {onlyDisagreements && !loading && !disagreements.length && <p role="status" className="p-3 text-sm text-muted-foreground">{t('cpt.noDisagreements')}</p>}
          <div className="divide-y">{visibleTopics.map(topic =>
            <button key={topic.id} className={'block w-full break-words p-3 text-left text-sm hover:bg-muted ' + (selected === topic.id ? 'border-l-2 border-primary bg-muted font-medium' : '')}
              aria-current={selected === topic.id || undefined} disabled={creating} onClick={() => select(topic.id)}>
              {topic.focus_kind && <span className="mb-1 block text-xs text-muted-foreground">{topic.focus_kind}</span>}
              <span>{topic.focus_question || topic.title}</span>
              {topic.merged_into && <span className="block text-xs text-muted-foreground">{t('cpt.correct.redirect', { id: topic.merged_into })}</span>}
            </button>)}</div>
          {totalPages > 1 && <div className="flex flex-wrap items-center justify-between gap-1 border-t p-2">
            <Button size="sm" variant="outline" disabled={page === 1} onClick={() => setBrowsingPage(page - 1)}>{t('pagination.prevPage')}</Button>
            <span aria-live="polite" className="text-xs tabular-nums text-muted-foreground">{t('cpt.topicPage', { page, total: totalPages })}</span>
            <Button size="sm" variant="outline" disabled={page === totalPages} onClick={() => setBrowsingPage(page + 1)}>{t('pagination.nextPage')}</Button>
          </div>}
        </nav>
      </aside>
      {selected ? <div className="min-w-0 space-y-3">{discoveryWarning && <p role="status" className="text-sm">{discoveryWarning}</p>}
        <TopicDetail key={selected} id={selected} refreshVersion={refresh} topics={topics}
          onCorrected={() => setRefresh(n => n + 1)} onSelect={select} /></div> :
        <p className="p-3 text-sm text-muted-foreground">{loading ? '正在读取议题…' : caseId ? '创建后会带入本案的两条原文。' : '暂无选中的议题。可在左侧创建，或从冲突案件带入材料。'}</p>}
    </div>
  </section>
}
