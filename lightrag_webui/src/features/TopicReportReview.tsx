import { useState } from 'react'
import Button from '@/components/ui/Button'
import type { Topic, TopicClaim, TopicFocus, TopicReport, TopicSentence } from '@/api/topicTypes'

const input = 'w-full rounded-md border border-input bg-background px-3 py-2 text-sm'
const panel = 'space-y-3 rounded-lg border p-4'
type Section = 'sentences' | 'current'
const labels: Record<Section, string> = { sentences: '讨论经过', current: '现行口径' }
const sections: Section[] = ['sentences', 'current']
const kindDescriptions: Record<string, string> = {
  '互补说明': '几份材料可以一起理解，一份补充了另一份的理由、条件或做法。',
  '观点分歧': '材料对同一个问题提出了不同主张。',
  '制度或版本冲突': '不同材料记载的规定或决定有出入，需要核对适用范围和版本。',
  '证据不足': '现有原句还不足以说明各方的关系或结论。',
}
const focusKinds = ['观点分歧', '制度或版本冲突', '互补说明', '证据不足']

export function Source({ claim }: { claim: TopicClaim }) {
  return <div className="space-y-1 text-sm">
    <blockquote className="whitespace-pre-wrap break-words border-l-2 pl-3">{claim.quote}</blockquote>
    <div className="break-all text-xs text-muted-foreground">{claim.file_path} · {claim.chunk_id} · 偏移 {claim.start_offset}</div>
    {claim.scope && <p className="text-xs">适用范围 {claim.scope}</p>}
    {claim.context && claim.context !== claim.quote && <details className="text-xs">
      <summary className="cursor-pointer">查看上下文</summary><p className="whitespace-pre-wrap break-words py-2">{claim.context}</p>
    </details>}
  </div>
}

function CitedSentence({ sentence, members }: { sentence: TopicSentence; members: TopicClaim[] }) {
  return <div className="mt-2 text-sm">
    <p className="whitespace-pre-wrap">{sentence.text}</p>
    <details><summary className="cursor-pointer text-xs text-muted-foreground">原文依据 {sentence.evidence_ids.map(id => '#' + id).join('、')}</summary>
      {sentence.evidence_ids.map(id => {
        const claim = members.find(item => item.id === id)
        return <div key={id} className="my-2 pl-3">#{id} {claim ? <Source claim={claim} /> : '该证据已移出当前议题或撤回。'}</div>
      })}
    </details>
  </div>
}

function FocusSummary({ focus }: { focus: TopicFocus }) {
  return <section className="rounded-lg border border-primary/20 bg-muted/30 p-4 md:p-5">
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
      <h3 className="text-sm font-semibold">讨论的问题</h3>
      <span className="border-l pl-3 text-sm text-muted-foreground">{focus.kind}</span>
    </div>
    <p className="mt-2 text-lg font-semibold leading-relaxed text-foreground">{focus.question}</p>
    {kindDescriptions[focus.kind] && <p className="mt-1 text-sm text-muted-foreground">{kindDescriptions[focus.kind]}</p>}
    {focus.positions.length > 0 && <div className="mt-4 grid gap-3 sm:grid-cols-2">{focus.positions.map((position, i) =>
      <div key={i} className="rounded-md border bg-background px-4 py-3">
        <h4 className="text-sm font-semibold">{position.label}</h4>
        <p className="mt-1 text-sm leading-relaxed">{position.text}</p>
      </div>)}</div>}
  </section>
}

function Paragraph({ rows }: { rows: TopicSentence[] }) {
  return <p className="max-w-[76ch] whitespace-pre-line break-words leading-8">
    {rows.map(row => row.text.trim()).join('')}
  </p>
}

function reportKey(row: TopicSentence) {
  return JSON.stringify([row.text.trim(), [...row.evidence_ids].sort((a, b) => a - b)])
}

function Changes({ previous, draft, members }: { previous: TopicReport; draft: TopicReport; members: TopicClaim[] }) {
  return <details className={panel}><summary className="cursor-pointer font-semibold">对照上次发布稿</summary>
    {sections.map(key => {
      const oldRows = previous[key], newRows = draft[key]
      const oldSet = new Set(oldRows.map(reportKey)), newSet = new Set(newRows.map(reportKey))
      const added = newRows.filter(row => !oldSet.has(reportKey(row)))
      const removed = oldRows.filter(row => !newSet.has(reportKey(row)))
      return <div key={key}>
        <h4 className="text-sm font-semibold">{labels[key]}</h4>
        {removed.length > 0 && <div className="my-2 rounded border-l-2 px-3 py-1"><span className="text-xs">上版删改句</span>
          {removed.map((row, i) => <CitedSentence key={i} sentence={row} members={members} />)}</div>}
        {added.length > 0 && <div className="my-2 rounded border-l-2 border-primary px-3 py-1"><span className="text-xs">本版新增或改写</span>
          {added.map((row, i) => <CitedSentence key={i} sentence={row} members={members} />)}</div>}
        {!added.length && !removed.length && <p className="text-xs text-muted-foreground">
          {oldRows.map(reportKey).join() === newRows.map(reportKey).join() ? '正文与引用一致' : '句序已调整'}</p>}
      </div>
    })}
  </details>
}

export function VersionHistory({ topic }: { topic: Topic }) {
  if (!topic.history.length) return null
  return <section className={panel}><h3 className="font-semibold">版本记录</h3>
    {[...topic.history].sort((a, b) => b.revision - a.revision).map(version =>
      <details key={version.revision}><summary className="cursor-pointer text-sm">
        版本 {version.revision} · {version.actor} · {new Date(version.created_at * 1000).toLocaleString('zh-CN')}
        {!version.valid && ' · 已停用'}</summary>
      {version.report.focus && <FocusSummary focus={version.report.focus} />}
      {sections.map(key => <div key={key} className="my-3 pl-3"><h4 className="text-sm font-medium">{labels[key]}
        {key === 'current' && (version.approve_current ? ' · 已核准' : ' · 未单独核准')}</h4>
      {version.report[key].map((row, i) => <CitedSentence key={i} sentence={row} members={topic.members} />)}
      </div>)}
      </details>)}
  </section>
}

export default function TopicReportReview({ topic, draft, busy, onPublish }: {
  topic: Topic; draft: TopicReport; busy: boolean
  onPublish: (report: TopicReport, actor: string, approveCurrent: boolean) => void
}) {
  const [report, setReport] = useState<TopicReport>(draft)
  const [actor, setActor] = useState('')
  const active = topic.history.find(version => version.valid)
  const approvedDraft = active?.revision === topic.revision && active.approve_current
  const [approveCurrent, setApproveCurrent] = useState(Boolean(approvedDraft))
  const currentLabel = report.current.length && !(approvedDraft && report.current === draft.current)
    ? '现行口径候选 · 待人工核准' : '现行口径'
  const cited = (row: TopicSentence) => Boolean(row.text.trim() && row.evidence_ids.length &&
    row.evidence_ids.every(id => topic.members.some(member => member.id === id)))
  const valid = report.sentences.length > 0 && sections.every(key => report[key].every(cited)) &&
    (!report.focus || Boolean(report.focus.question.trim() && focusKinds.includes(report.focus.kind) &&
      report.focus.positions.length >= (focusKinds.slice(0, 2).includes(report.focus.kind) ? 2 : 1) &&
      report.focus.positions.every(row => row.label.trim() && cited(row))))
  function changeFocus(focus: TopicFocus) {
    setReport(before => ({ ...before, focus }))
  }
  function change(section: Section, rows: TopicSentence[]) {
    setReport(before => ({ ...before, [section]: rows }))
    if (section === 'current') setApproveCurrent(false)
  }
  return <div className="space-y-4">
    <section className="space-y-4 rounded-lg border bg-background p-4 md:p-5">
      <h3 className="font-semibold">整理后的段落</h3>
      {report !== draft && <p className="text-xs text-muted-foreground">本次编辑尚未保存。</p>}
      <Paragraph rows={report.sentences} />
      <details className="rounded-md bg-muted/40 px-3 py-2"><summary className="cursor-pointer text-sm font-medium">核对主张和逐句原文</summary>
        {report.focus?.positions.map((position, i) => <div className="mt-3" key={i}>
          <h4 className="text-xs font-semibold">{position.label}</h4><CitedSentence sentence={position} members={topic.members} />
        </div>)}
        {sections.map(key => report[key].length > 0 && <div className="mt-3" key={key}><h4 className="text-xs font-semibold">{labels[key]}</h4>
          {report[key].map((row, i) => <CitedSentence key={i} sentence={row} members={topic.members} />)}
        </div>)}
      </details>
      {report.focus ? <FocusSummary focus={report.focus} /> : <section className={panel}>
        <h3 className="text-sm font-semibold">讨论的问题</h3>
        <p className="text-sm text-muted-foreground">此版本尚未整理各方主张。点击「重新整理」可补充各方主张。</p>
      </section>}
      <div className="border-t pt-3"><h4 className="text-sm font-semibold">{currentLabel}</h4>
        {report.current.length ? <Paragraph rows={report.current} /> :
          <p className="mt-1 text-sm text-muted-foreground">本版没有提出新的现行口径。</p>}
        {active?.current_revision && active.current_revision !== active.revision &&
          <p className="text-xs text-muted-foreground">现行口径查询仍使用第 {active.current_revision} 版中人工核准的内容。</p>}
      </div>
      <details className="space-y-3 border-t py-2"><summary className="cursor-pointer text-sm font-medium">人工修订或核准现行口径</summary>
        {report.focus && <fieldset disabled={busy} className="space-y-2">
          <legend className="font-medium">讨论的问题</legend>
          <label className="block text-sm">材料之间的关系<select className={input} value={report.focus.kind}
            onChange={e => changeFocus({ ...report.focus!, kind: e.target.value })}>
            {focusKinds.map(kind => <option key={kind}>{kind}</option>)}
          </select></label>
          <label className="block text-sm">焦点问题<input className={input} maxLength={100} value={report.focus.question}
            onChange={e => changeFocus({ ...report.focus!, question: e.target.value })} /></label>
          {report.focus.positions.map((p, i) => {
            function replace(position: TopicFocus['positions'][number]) {
              const focus = report.focus!
              changeFocus({ ...focus, positions: focus.positions.map((row, index) => index === i ? position : row) })
            }
            return <div className="space-y-2 rounded-md bg-muted/50 p-3" key={i}>
              <label className="block text-sm">主张名称<input className={input} maxLength={40} value={p.label} onChange={e => replace({ ...p, label: e.target.value })} /></label>
              <label className="block text-sm">主张说明<textarea className={input} maxLength={110} value={p.text} onChange={e => replace({ ...p, text: e.target.value })} /></label>
              <details><summary className="cursor-pointer text-sm">主张引证</summary>
                {topic.members.map(claim => <label className="my-2 block text-sm" key={claim.id}>
                  <input type="checkbox" checked={p.evidence_ids.includes(claim.id)} onChange={e =>
                    replace({ ...p, evidence_ids: e.target.checked ? [...p.evidence_ids, claim.id] : p.evidence_ids.filter(id => id !== claim.id) })} />
                  <span className="ml-2">#{claim.id} {claim.quote}</span>
                </label>)}
              </details>
              <Button size="sm" variant="ghost" onClick={() => changeFocus({ ...report.focus!, positions: report.focus!.positions.filter((_, j) => j !== i) })}>移除主张</Button>
            </div>
          })}
          {report.focus.positions.length < 3 && <Button size="sm" variant="outline" onClick={() => changeFocus({
            ...report.focus!, positions: [...report.focus!.positions, { label: '', text: '', evidence_ids: [] }]
          })}>添加主张</Button>}
        </fieldset>}
        {sections.map(key => <fieldset key={key} disabled={busy} className="space-y-2">
          <legend className="mb-2 font-medium">{labels[key]}</legend>
          {!report[key].length && <p className="text-sm text-muted-foreground">尚无可确认的{labels[key]}。</p>}
          {report[key].map((row, index) => {
            const rows = report[key]
            const replace = (value: TopicSentence) => change(key, rows.map((entry, i) => index === i ? value : entry))
            return <div key={index} className="space-y-2 rounded-md bg-muted/50 p-3">
              <textarea className={input} aria-label={labels[key] + '第' + (index + 1) + '句'} rows={2} value={row.text}
                onChange={e => replace({ ...row, text: e.target.value })} />
              <details><summary className="cursor-pointer text-sm">逐句引证 {row.evidence_ids.length ? row.evidence_ids.map(id => '#' + id).join('、') : '请选择原文'}</summary>
                <div className="mt-2 max-h-64 space-y-3 overflow-auto">{topic.members.map(claim => <label key={claim.id} className="block">
                  <input type="checkbox" checked={row.evidence_ids.includes(claim.id)} onChange={e =>
                    replace({ ...row, evidence_ids: e.target.checked ? [...row.evidence_ids, claim.id] : row.evidence_ids.filter(id => id !== claim.id) })} />
                  <span className="ml-2 text-sm">引用 #{claim.id}</span><Source claim={claim} />
                </label>)}</div>
              </details>
              <div className="flex gap-2">{index > 0 && <Button size="sm" variant="ghost" onClick={() => {
                const ordered = [...rows]; [ordered[index - 1], ordered[index]] = [ordered[index], ordered[index - 1]]
                change(key, ordered)
              }}>上移</Button>}
              <Button size="sm" variant="ghost" onClick={() => change(key, rows.filter((_, i) => i !== index))}>移除本句</Button>
              </div>
            </div>
          })}
          <Button size="sm" variant="outline" onClick={() => change(key, [...report[key], { text: '', evidence_ids: [] }])}>添加{labels[key]}句子</Button>
        </fieldset>)}
        <form className="space-y-3" onSubmit={e => {
          e.preventDefault()
          if (valid && actor.trim() && !busy) onPublish(report, actor.trim(), approveCurrent && report.current.length > 0)
        }}>
          <label className="block text-sm">审核人<input className={input} required value={actor} maxLength={256} onChange={e => setActor(e.target.value)} /></label>
          {report.current.length > 0 && <label className="block text-sm"><input type="checkbox" checked={approveCurrent}
            onChange={e => setApproveCurrent(e.target.checked)} /> 已核对适用范围与生效依据，同时批准现行口径供问答使用</label>}
          {!valid && <p className="text-sm text-destructive">请在「讨论经过」中至少保留一句话，并为每句话勾选原文依据。</p>}
          <Button disabled={busy || !actor.trim() || !valid} type="submit">保存人工版本</Button>
        </form>
      </details>
      {report.critique.length > 0 && <details><summary className="cursor-pointer text-sm font-medium">质询意见（{report.critique.length}）</summary>
        <ul className="list-disc pl-5 text-sm">{report.critique.map((text, i) => <li key={i}>{text}</li>)}</ul></details>}
      {report.gaps.length > 0 && <details><summary className="cursor-pointer text-sm font-medium">待核实事项（{report.gaps.length}）</summary>
        <ul className="list-disc pl-5 text-sm">{report.gaps.map((text, i) => <li key={i}>{text}</li>)}</ul></details>}
    </section>
    {topic.published && (topic.revision !== active?.revision || report !== draft) &&
      <Changes previous={topic.published} draft={report} members={topic.members} />}
  </div>
}
