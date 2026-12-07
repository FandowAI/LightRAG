import { useEffect, useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { axiosInstance } from '@/api/lightrag'
import Button from '@/components/ui/Button'
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/Tooltip'
import { useSettingsStore } from '@/stores/settings'
import { corpusDetailUrl } from '@/lib/corpusLink'

const base = '/knowledge-conflicts'
const pageSize = 10
const field = 'mt-1 w-full rounded-md border border-input bg-background px-3 py-2 text-sm'
const actions = {
  choose_left: '采用左侧说法', choose_right: '采用右侧说法',
  keep_both: '两条均保留', merge: '合并表述', defer: '待补证'
}
type Action = keyof typeof actions
type Claim = {
  id: number; subject: string; predicate: string; value: string; scope: string
  quote: string; file_path: string; chunk_id: string; start_offset: number
}
type Decision = {
  actor: string; action: Action; rationale: string; merged_text: string; decided_at: number
}
type Case = {
  id: number; status: 'open' | 'resolved'; left: Claim; right: Claim; history: Decision[]
}
const queueLabels = {
  unassigned: '尚未入队', queued: '已排队', running: '核对证据中',
  awaiting_application: '等待写入裁决', retryable_failed: '失败可重试',
  failed: '重试已用尽', deferred: '人工暂缓'
}
type Counts = {
  jobs: Record<string, number>
  cases: Record<string, number>
  adjudication?: Record<keyof typeof queueLabels, number>
}
type Debate = {
  status: 'none' | 'running' | 'completed' | 'failed'
  phase?: 'queued' | 'running'
  error?: string
  result: null | {
    rounds: { role: string; argument: string; evidence_ids: number[] }[]
    recommendation: string; rationale: string; missing_evidence: string
    source_context?: Record<string, { heading: string; excerpt: string; file_path: string } | null>
  }
}

function failure(error: unknown) {
  return error instanceof Error ? error.message : '请求失败，请稍后重试。'
}

function reviewQuestion({ left, right }: Case) {
  if (left.subject === right.subject && left.predicate === right.predicate) {
    if (/^(支持|反对).+的观点$/.test(left.subject)) {
      return `同为「${left.subject}」，两处提到的「${left.predicate}」能否同时成立？`
    }
    return `关于「${left.subject}」的「${left.predicate}」，两条说法能否同时成立？`
  }
  return `「${left.subject}」与「${right.subject}」的说法能否同时成立？`
}

const advice: Record<Action, string> = {
  choose_left: '建议采用说法一', choose_right: '建议采用说法二',
  keep_both: '建议两条说法并存', merge: '建议合成一条表述', defer: '证据尚不足，建议暂缓判断'
}

function Evidence({ claim, side }: { claim: Claim; side: string }) {
  return <article className="min-w-0 rounded-lg border p-4" id={`conflict-claim-${claim.id}`}>
    <h3 className="text-xs font-semibold text-muted-foreground">{side}</h3>
    <p className="mt-2 line-clamp-3 break-words text-sm leading-relaxed">{claim.value}</p>
    {claim.scope && <p className="mt-1 text-xs text-muted-foreground">适用范围 {claim.scope}</p>}
    <details className="mt-2 text-xs text-muted-foreground">
      <summary className="cursor-pointer">查看原文与出处 · #{claim.id}</summary>
      <blockquote className="my-3 whitespace-pre-wrap break-words border-l-2 border-primary/50 pl-3 text-sm leading-relaxed text-foreground">{claim.quote}</blockquote>
      <p className="break-all">来源 {claim.file_path}</p>
      <p className="mt-1 break-all">文本块 {claim.chunk_id} · 字符偏移 {claim.start_offset}</p>
    </details>
  </article>
}

function RewriteLinks({ caseId }: { caseId: number }) {
  type RelatedTopic = { id: number; title: string; summary_text?: string | null; focus_question?: string | null; focus_kind?: string | null }
  const [topics, setTopics] = useState<RelatedTopic[]>([])
  const [error, setError] = useState(false)
  const [creating, setCreating] = useState(false)
  const [creationError, setCreationError] = useState('')
  const [createdId, setCreatedId] = useState<number | null>(null)
  useEffect(() => {
    const abort = new AbortController()
    axiosInstance.get<RelatedTopic[]>(`${base}/cases/${caseId}/topics`, { signal: abort.signal }).then(({ data }) => {
      if (!abort.signal.aborted) setTopics(data)
    }).catch(() => { if (!abort.signal.aborted) setError(true) })
    return () => abort.abort()
  }, [caseId])

  function topicUrl(topicId?: number) {
    return topicId ? corpusDetailUrl('topic', topicId) : corpusDetailUrl('case', caseId)
  }

  return <div className="space-y-2">
    {topics.map(topic => <section key={topic.id} className="space-y-2 rounded-md border-l-2 border-primary/60 bg-muted/40 p-3">
      <h3 className="font-semibold">关联议题的改写</h3>
      {topic.focus_question && <p className="text-sm font-medium">{topic.focus_kind && <span>{topic.focus_kind} · </span>}{topic.focus_question}</p>}
      {topic.summary_text && <p className="whitespace-pre-wrap break-words text-sm leading-relaxed">{topic.summary_text}</p>}
      <a href={topicUrl(topic.id).href} className="inline-block text-sm font-semibold text-primary underline underline-offset-4">查看改写 · {topic.title}</a>
    </section>)}
    {createdId && <a href={topicUrl(createdId).href} className="inline-block text-sm font-semibold text-primary underline">查看议题整理稿</a>}
    {!topics.length && !createdId && <TooltipProvider delayDuration={300}><Tooltip>
      <TooltipTrigger asChild><Button size="sm" variant="outline" disabled={creating} onClick={async () => {
        setCreating(true); setCreationError('')
        try {
          const { data } = await axiosInstance.post<{ id: number }>(`${base}/cases/${caseId}/topic-from-case`)
          setCreatedId(data.id)
        } catch (cause) { setCreationError(failure(cause)) }
        finally { setCreating(false) }
      }}>{creating ? '正在创建并提交整理…' : '根据两条原文生成议题整理稿'}</Button></TooltipTrigger>
      <TooltipContent className="max-w-[min(24rem,calc(100vw-2rem))]">自动创建或复用议题，带入双方原文并提交 AI 整理；不会自动裁决或关闭案件。</TooltipContent>
    </Tooltip></TooltipProvider>}
    {topics.length > 0 && <Button size="sm" variant="ghost" onClick={() => {
      window.history.replaceState(window.history.state, '', topicUrl())
      useSettingsStore.getState().setCurrentTab('topics')
    }}>另建改写议题</Button>}
    {creationError && <p role="alert" className="text-sm text-destructive">创建议题失败：{creationError}</p>}
    {error && <span className="text-xs text-muted-foreground">已有改写暂时无法读取。</span>}
  </div>
}

function DebatePanel({ item, hasQueue }: { item: Case; hasQueue: boolean }) {
  const [debate, setDebate] = useState<Debate | null>(null)
  const [error, setError] = useState('')
  const [starting, setStarting] = useState(false)
  const [refresh, setRefresh] = useState(0)
  const url = `${base}/cases/${item.id}/debate`

  useEffect(() => {
    const abort = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    async function read() {
      try {
        const { data } = await axiosInstance.get<Debate>(url, { signal: abort.signal })
        if (abort.signal.aborted) return
        setDebate(data)
        setError('')
        if (data.status === 'running' || (hasQueue && item.status === 'open' && data.status !== 'completed')) {
          timer = setTimeout(read, 5000)
        }
      } catch (cause) {
        if (!abort.signal.aborted) setError(failure(cause))
      }
    }
    void read()
    return () => { abort.abort(); clearTimeout(timer) }
  }, [url, refresh, item.status, hasQueue])

  async function start() {
    setStarting(true)
    setError('')
    try {
      const { data } = await axiosInstance.post<Debate>(url, null, { params: debate?.status === 'completed' ? { refresh: true } : undefined })
      setDebate(data)
      setRefresh(n => n + 1)
    } catch (cause) { setError(failure(cause)) }
    finally { setStarting(false) }
  }

  const result = debate?.result
  return <section className="space-y-3 rounded-lg border p-4">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h3 className="font-semibold">AI 核对意见</h3>
      {item.status === 'open' && (debate?.status === 'none' || debate?.status === 'failed' || debate?.status === 'completed') &&
        <Button size="sm" variant="outline" onClick={start} disabled={starting}>{starting ? '正在启动…' : debate.status === 'none' ? '发起辩论' : '重新辩论'}</Button>}
    </div>
    {error && <div role="alert" className="text-sm text-destructive">{error} <Button variant="link" size="sm" onClick={() => setRefresh(n => n + 1)}>重新读取</Button></div>}
    {!debate && !error && <p className="text-sm text-muted-foreground">正在读取辩论记录…</p>}
    {debate?.status === 'none' && <p className="text-sm text-muted-foreground">此案暂无辩论记录。</p>}
    {debate?.status === 'running' && <p role="status" className="text-sm text-muted-foreground">{debate.phase === 'queued' ? '辩论已排队。' : '正在核对双方证据。'}完成后自动显示结论。</p>}
    {debate?.status === 'failed' && <p role="alert" className="text-sm text-destructive">辩论失败。{debate.error}</p>}
    {result && <>
      <div className="rounded-md bg-muted p-3 text-sm">
        <p className="font-semibold">{Object.hasOwn(advice, result.recommendation) ? advice[result.recommendation as Action] : result.recommendation}</p>
        {result.rationale.length <= 160
          ? <p className="mt-1 whitespace-pre-wrap break-words">{result.rationale}</p>
          : <details className="mt-2"><summary className="cursor-pointer">查看判断理由</summary>
            <p className="mt-2 whitespace-pre-wrap break-words">{result.rationale}</p></details>}
        {result.missing_evidence && <p className="mt-2 whitespace-pre-wrap break-words">待补证据 {result.missing_evidence}</p>}
      </div>
      <details>
        <summary className="cursor-pointer text-sm font-medium">查看发言与质询（{result.rounds.length} 条）</summary>
        <ol className="mt-3 space-y-3">{result.rounds.map((round, i) => <li key={i} className="border-l-2 pl-3 text-sm">
          <p className="font-medium">{round.role}</p>
          <p className="mt-1 whitespace-pre-wrap break-words">{round.argument}</p>
          <p className="mt-1 text-xs text-muted-foreground">引用 {round.evidence_ids.map(id => id === item.left.id ? `左侧 #${id}` : id === item.right.id ? `右侧 #${id}` : `#${id}`).join('、')}</p>
        </li>)}</ol>
      </details>
      {result.source_context && <details>
        <summary className="cursor-pointer text-sm font-medium">查看辩论使用的原文上下文</summary>
        {(['left', 'right'] as const).map(side => {
          const source = result.source_context?.[side]
          return <div key={side} className="mt-2 rounded border p-3 text-sm">
            <p className="font-medium">{side === 'left' ? '说法一' : '说法二'} · {source?.file_path || '原文'}</p>
            {source ? <><p>所属标题：{source.heading || '未找到'}</p><p className="whitespace-pre-wrap">{source.excerpt}</p></> : <p>未能可靠定位补充上下文。</p>}
          </div>
        })}
      </details>}
    </>}
  </section>
}

function ReviewDetail({ item, onSaved, hasQueue }: { item: Case; onSaved: (item: Case) => void; hasQueue: boolean }) {
  const [action, setAction] = useState<Action | ''>('')
  const [actor, setActor] = useState('')
  const [rationale, setRationale] = useState('')
  const [mergedText, setMergedText] = useState('')
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')

  async function save(event: FormEvent) {
    event.preventDefault()
    if (!action || !actor.trim() || !rationale.trim() || (action === 'merge' && !mergedText.trim())) return
    setSaving(true)
    setError('')
    try {
      const { data } = await axiosInstance.post<Case>(`${base}/cases/${item.id}/decision`, {
        action, actor: actor.trim(), rationale: rationale.trim(),
        merged_text: action === 'merge' ? mergedText.trim() : null
      })
      setAction('')
      setRationale('')
      setMergedText('')
      onSaved(data)
    } catch (cause) { setError(failure(cause)) }
    finally { setSaving(false) }
  }

  return <div className="min-w-0 space-y-4">
    <div className="rounded-lg border p-4">
      <p className="text-xs text-muted-foreground">案件 #{item.id} · {item.status === 'open' ? '待处理' : '已裁决'}</p>
      <h2 className="mt-1 text-lg font-semibold">{reviewQuestion(item)}</h2>
      {item.history.length > 0 && <p className="mt-1 text-sm">最近裁决 · {actions[item.history[item.history.length - 1].action]} · {item.history[item.history.length - 1].actor}</p>}
      <div className="my-3 grid gap-3 lg:grid-cols-2"><Evidence claim={item.left} side="说法一" /><Evidence claim={item.right} side="说法二" /></div>
    </div>
    <DebatePanel item={item} hasQueue={hasQueue} />
    <RewriteLinks key={item.id} caseId={item.id} />
    {item.history.length > 0 && <section className="space-y-2 rounded-lg border p-4">
      <h3 className="font-semibold">案件处理记录</h3>
      {item.history.map((decision, i) => <article key={i} className="text-sm">
        <p className="font-medium">{actions[decision.action]} · {decision.actor}</p>
        <time className="text-xs text-muted-foreground">{new Date(decision.decided_at * 1000).toLocaleString('zh-CN')}</time>
        <p className="whitespace-pre-wrap break-words">{decision.rationale}</p>
        {decision.merged_text && <p className="mt-1 whitespace-pre-wrap break-words">合并表述 {decision.merged_text}</p>}
      </article>)}
    </section>}
    {item.status === 'open' && <form onSubmit={save} className="space-y-3 rounded-lg border p-4">
      <h3 className="font-semibold">人工裁决</h3>
      <fieldset disabled={saving} className="space-y-3">
        <div className="grid gap-3 sm:grid-cols-2">
          <label className="text-sm">处理方式<select className={field} required value={action} onChange={e => setAction(e.target.value as Action)}>
            <option value="">请选择</option>{Object.entries(actions).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
          </select></label>
          <label className="text-sm">处理人<input className={field} maxLength={256} required value={actor} onChange={e => setActor(e.target.value)} /></label>
        </div>
        <label className="block text-sm">裁决依据<textarea className={field} rows={2} maxLength={4096} required value={rationale} onChange={e => setRationale(e.target.value)} /></label>
        {action === 'merge' && <label className="block text-sm">合并后的完整表述<textarea className={field} rows={3} maxLength={8192} required value={mergedText} onChange={e => setMergedText(e.target.value)} /></label>}
        {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
        <Button size="sm" type="submit" disabled={!action || !actor.trim() || !rationale.trim() || (action === 'merge' && !mergedText.trim())}>{saving ? '正在保存…' : '提交人工裁决'}</Button>
      </fieldset>
    </form>}
  </div>
}

export default function KnowledgeConflictReview() {
  const { t } = useTranslation()
  const [filter, setFilter] = useState<'open' | 'resolved'>('open')
  const [offset, setOffset] = useState(0)
  const [rows, setRows] = useState<Case[]>([])
  const [counts, setCounts] = useState<Counts | null>(null)
  const [selected, setSelected] = useState<number | null>(null)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [loading, setLoading] = useState(true)
  const [refresh, setRefresh] = useState(0)
  useEffect(() => {
    const abort = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    Promise.all([
      axiosInstance.get<Counts>(base + '/status', { signal: abort.signal }),
      axiosInstance.get<Case[]>(base + '/cases', { params: { status: filter, limit: pageSize, offset }, signal: abort.signal })
    ]).then(([status, cases]) => {
      if (abort.signal.aborted) return
      setError('')
      setRows(cases.data)
      setCounts(status.data)
      if (!cases.data.length && offset > 0) setOffset(n => Math.max(0, n - pageSize))
      if ((status.data.cases.open ?? 0) > 0 || (status.data.jobs.running ?? 0) + (status.data.jobs.queued ?? 0) > 0) {
        timer = setTimeout(() => setRefresh(n => n + 1), 5000)
      }
    }).catch(cause => {
      if (!abort.signal.aborted) setError(failure(cause))
    }).finally(() => { if (!abort.signal.aborted) setLoading(false) })
    return () => { abort.abort(); clearTimeout(timer) }
  }, [filter, offset, refresh])

  const item = rows.find(row => row.id === selected) ?? rows[0]
  const total = counts?.cases[filter] ?? 0
  const queue = counts?.adjudication
  function switchFilter(next: typeof filter) {
    if (filter === next) return
    setLoading(true)
    setError('')
    setFilter(next)
    setOffset(0)
    setNotice('')
  }
  function changePage(next: number) {
    setLoading(true)
    setError('')
    setOffset(next)
  }
  function saved(updated: Case) {
    setRows(list => list.map(row => row.id === updated.id ? updated : row))
    setNotice(`案件 #${updated.id} 已记录人工裁决：${actions[updated.history[updated.history.length - 1].action]}。`)
    setRefresh(n => n + 1)
  }
  return <section aria-label={t('cpt.reviewSection')} className="space-y-4">
    <header className="flex flex-wrap items-start justify-between gap-3">
      {counts && <p className="mt-1 text-sm text-muted-foreground">文档分块检测 · 排队 {counts.jobs.queued ?? 0} · 运行中 {counts.jobs.running ?? 0} · 失败 {counts.jobs.failed ?? 0}</p>}
      <Button size="sm" variant="outline" disabled={loading} onClick={() => setRefresh(n => n + 1)}>刷新案件</Button>
    </header>
    {queue && <section aria-label="案件裁决进度" className="space-y-2 rounded-lg border p-4">
      <h2 className="text-sm font-semibold">案件裁决进度</h2>
      <ul className="flex flex-wrap gap-x-5 gap-y-1 text-sm">
        {Object.entries(queueLabels).map(([phase, label]) => {
          const count = queue[phase as keyof typeof queueLabels]
          return (count > 0 || phase === 'queued' || phase === 'running') &&
            <li key={phase}>{label} <strong className="tabular-nums">{count}</strong></li>
        })}
      </ul>
      <p className="text-xs text-muted-foreground">正文可以先保存双方记载。证据仍有分歧的案件保留在待核实列表，供人工处理。</p>
    </section>}
    {notice && <p role="status" className="rounded-md bg-muted px-3 py-2 text-sm">{notice}</p>}
    <div className="flex gap-2">
      {(['open', 'resolved'] as const).map(status => <Button key={status} size="sm" variant={filter === status ? 'default' : 'outline'} aria-pressed={filter === status} onClick={() => switchFilter(status)}>
        {status === 'open' ? '待处理' : '已裁决'}{counts ? `（${counts.cases[status] ?? 0}）` : ''}
      </Button>)}
    </div>
    {error ? <p role="alert" className="rounded-md border p-4 text-sm text-destructive">无法读取案件。{error}</p> :
      loading ? <p role="status" className="text-sm text-muted-foreground">正在加载案件…</p> :
        rows.length === 0 ? <p className="rounded-lg border p-6 text-sm text-muted-foreground">{filter === 'open' ? '当前没有待处理案件。文档入库后，后台检测会陆续生成候选案件。' : '暂无已裁决案件。'}</p> :
          <div className="grid items-start gap-5 md:grid-cols-[minmax(220px,29%)_minmax(0,1fr)]">
            <aside className="min-w-0 rounded-lg border">
              <nav aria-label="冲突案件列表" className="divide-y">{rows.map(row =>
                <button key={row.id} onClick={() => setSelected(row.id)} aria-current={item.id === row.id || undefined}
                  className={`block w-full p-3 text-left hover:bg-muted/60 ${item.id === row.id ? 'border-l-2 border-primary bg-muted' : ''}`}>
                  <span className="text-xs text-muted-foreground">#{row.id} · {row.status === 'open' ? '待核对' : '已裁决'}</span>
                  <span className="mt-1 block text-sm font-medium">{row.left.subject} · {row.left.predicate}</span>
                  <span className="mt-1 block truncate text-xs text-muted-foreground">① {row.left.value}</span>
                  <span className="block truncate text-xs text-muted-foreground">② {row.right.value}</span>
                </button>)}</nav>
              <div className="flex flex-wrap items-center justify-between gap-1 border-t p-2">
                <Button size="sm" variant="ghost" disabled={offset === 0} onClick={() => changePage(offset - pageSize)}>上一页</Button>
                <span className="text-xs text-muted-foreground">{Math.floor(offset / pageSize) + 1} / {Math.max(1, Math.ceil(total / pageSize))}</span>
                <Button size="sm" variant="ghost" disabled={offset + pageSize >= total} onClick={() => changePage(offset + pageSize)}>下一页</Button>
              </div>
            </aside>
            <ReviewDetail key={item.id} item={item} onSaved={saved} hasQueue={!!queue} />
          </div>}
  </section>
}
