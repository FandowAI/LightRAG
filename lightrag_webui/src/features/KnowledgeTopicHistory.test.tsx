import { afterEach, expect, test } from 'bun:test'
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
import { renderWithProviders } from '@/test/render'
import { axiosInstance } from '@/api/lightrag'
import type { Topic, TopicClaim } from '@/api/topicTypes'
import KnowledgeTopicHistory from './KnowledgeTopicHistory'

const originalAdapter = axiosInstance.defaults.adapter
const base = '/knowledge-conflicts/topics'
const claim: TopicClaim = {
  id: 441, subject: '激励试点', predicate: '试行', value: '销售一部获准试行。', quote: '销售一部可在六月试行自选。',
  scope: '销售一部', chunk_id: 'chunk-4', file_path: '试点通知.md', start_offset: 26
}
const draft = {
  sentences: [{ text: '六月，销售一部获准试行自选。', evidence_ids: [441] }],
  current: [{ text: '通知限于销售一部。', evidence_ids: [441] }], gaps: ['其他部门待核实'], critique: ['没有全面推广的依据']
}
function topic(): Topic {
  return {
    id: 7, title: '激励方案讨论', revision: 3, dirty: false, members: [claim], draft, published: null,
    published_valid: false, approved_current: false, history: [], generation_status: 'ready'
  }
}
afterEach(() => {
  cleanup(); axiosInstance.defaults.adapter = originalAdapter
  window.history.replaceState(null, '', '/webui/')
})

function mount(handler: (url: string, method: string, body?: Record<string, unknown>) => unknown) {
  axiosInstance.defaults.adapter = async config => {
    if (config.url === '/knowledge-conflicts/cpt/status') return {
      data: { summary: { processed_documents: 2, pending_documents: 1, review_required: 1 } },
      status: 200, statusText: 'OK', headers: {}, config
    }
    const data = await handler(config.url || '', config.method || 'get', config.data && JSON.parse(config.data))
    return { data, status: 200, statusText: 'OK', headers: {}, config }
  }
  renderWithProviders(<KnowledgeTopicHistory />)
}

test('topic paging follows a deep link, keeps the open draft while browsing, and reveals a newly created topic', async () => {
  window.history.replaceState(null, '', '/webui/?tab=topics&topic=3#/')
  const rows = Array.from({ length: 17 }, (_, i) => ({ ...topic(), id: 17 - i, title: '第' + (17 - i) + '项讨论' }))
  mount((url, method, body) => {
    if (url === base && method === 'post') {
      const created = { ...topic(), id: 18, title: String(body!.title) }
      rows.unshift(created)
      return created
    }
    if (url === base) return rows
    const found = rows.find(row => url === base + '/' + row.id)
    if (found) return found
    throw new Error('Unexpected route: ' + url)
  })
  const list = within(screen.getByRole('navigation', { name: '议题列表' }))
  expect((await list.findByRole('button', { name: '第3项讨论' })).getAttribute('aria-current')).toBe('true')
  expect(list.getByText('Page 2 of 3')).toBeTruthy()
  expect(list.getAllByRole('button', { name: /项讨论$/ })).toHaveLength(8)
  fireEvent.click(list.getByRole('button', { name: 'Next Page' }))
  expect(list.getAllByRole('button', { name: /项讨论$/ })).toHaveLength(1)
  expect((list.getByRole('button', { name: 'Next Page' }) as HTMLButtonElement).disabled).toBe(true)
  await screen.findByRole('heading', { name: '第3项讨论' })
  fireEvent.click(list.getByRole('button', { name: '第1项讨论' }))
  await screen.findByRole('heading', { name: '第1项讨论' })
  expect(window.location.search).toContain('topic=1')
  fireEvent.change(screen.getByLabelText('新建议题'), { target: { value: '新增讨论' } })
  fireEvent.click(screen.getByRole('button', { name: '创建议题' }))
  await screen.findByRole('heading', { name: '新增讨论' })
  expect(list.getByText('Page 1 of 3')).toBeTruthy()
  expect(list.getByRole('button', { name: '新增讨论' }).getAttribute('aria-current')).toBe('true')
  expect((list.getByRole('button', { name: 'Previous Page' }) as HTMLButtonElement).disabled).toBe(true)
})

test('disagreement counts and pages use only classified disagreements and preserve the open topic', async () => {
  const kinds = [null, '证据不足', '互补说明', ...Array.from({ length: 12 }, (_, i) => i % 2 ? '观点分歧' : '制度或版本冲突')]
  const rows = kinds.map((kind, i) => ({ ...topic(), id: i + 1, title: '材料' + (i + 1), focus_kind: kind }))
  mount((url, method, body) => {
    if (url === base && method === 'post') {
      const created = { ...topic(), id: 25, title: String(body!.title), focus_kind: null }
      rows.unshift(created)
      return created
    }
    if (url === base) return rows
    const found = rows.find(row => url === base + '/' + row.id)
    if (found) return found
    throw new Error('Unexpected route: ' + url)
  })
  const list = within(screen.getByRole('navigation', { name: '议题列表' }))
  fireEvent.click(await list.findByRole('button', { name: 'Disagreements (12)' }))
  expect(list.getByText('Page 1 of 2')).toBeTruthy()
  expect(list.queryByRole('button', { name: '材料1' })).toBeNull()
  expect(list.queryByText('互补说明')).toBeNull()
  expect(list.queryByText('证据不足')).toBeNull()
  await screen.findByRole('heading', { name: '材料1' })
  fireEvent.click(list.getByRole('button', { name: 'Next Page' }))
  expect(list.getAllByRole('button', { name: /材料\d+$/ })).toHaveLength(4)
  fireEvent.click(list.getByRole('button', { name: /材料15$/ }))
  await screen.findByRole('heading', { name: '材料15' })
  expect(list.getByRole('button', { name: 'Disagreements (12)' }).getAttribute('aria-pressed')).toBe('true')
  fireEvent.change(screen.getByLabelText('新建议题'), { target: { value: '新建未分类材料' } })
  fireEvent.click(screen.getByRole('button', { name: '创建议题' }))
  await screen.findByRole('heading', { name: '新建未分类材料' })
  expect(list.getByRole('button', { name: 'All topics (16)' }).getAttribute('aria-pressed')).toBe('true')
  expect(list.getByRole('button', { name: '新建未分类材料' }).getAttribute('aria-current')).toBe('true')
})

test('an AI rewrite is searchable on arrival, and current policy can be approved separately', async () => {
  const item = topic()
  item.published = draft
  item.published_valid = true
  item.verification_status = 'needs_review'
  item.history = [{ origin: 'ai', revision: 3, actor: 'AI 自动改写', valid: true, created_at: 111, report: draft, approve_current: false, current_revision: 2 }]
  const writes: Record<string, unknown>[] = []
  mount((url, method, body) => {
    if (url === base) return [item]
    if (url === base + '/7') return item
    if (url.endsWith('/publish') && method === 'post') {
      writes.push(body!)
      item.revision = 4
      item.history[0].valid = false
      item.history.unshift({ origin: 'human', revision: 4, actor: '业务负责人', valid: true, created_at: 222, report: draft, approve_current: true, current_revision: 4 })
      return item
    }
    throw new Error('Unexpected route: ' + url)
  })
  await screen.findByText('AI 已自动保存第 3 版整理稿，普通检索已使用此版。')
  expect(screen.getByText(/Evidence requires human review/).textContent).toContain('Accounts saved')
  expect(writes).toHaveLength(0)
  expect(screen.getByText('现行口径候选 · 待人工核准').textContent).toContain('待人工核准')
  expect(screen.getByText(/现行口径查询仍使用第 2 版/).textContent).toContain('人工核准')
  expect(screen.getByText('人工修订或核准现行口径').closest('details')?.open).toBe(false)
  fireEvent.click(screen.getByText('人工修订或核准现行口径'))
  fireEvent.change(screen.getByLabelText('审核人'), { target: { value: '业务负责人' } })
  fireEvent.click(screen.getByLabelText(/同时批准现行口径/))
  fireEvent.click(screen.getByRole('button', { name: '保存人工版本' }))
  await waitFor(() => expect(writes).toHaveLength(1))
  expect(writes[0].approve_current).toBe(true)
  await screen.findByText('第 4 版整理稿已用于普通检索，由业务负责人保存。')
})

test('reviewer edits a cited historical sentence and separately decides whether to approve current policy', async () => {
  const item = topic()
  const writes: Record<string, unknown>[] = []
  mount((url, method, body) => {
    if (url === base) return [item]
    if (url === base + '/7') return item
    if (url.endsWith('/publish') && method === 'post') { writes.push(body!); return { ...item, revision: 4 } }
    throw new Error('Unexpected route: ' + url)
  })
  await screen.findByRole('heading', { name: '整理后的段落' })
  expect(screen.getByText(/此版本尚未整理各方主张/).textContent).toContain('重新整理')
  expect(screen.getByText(/此稿尚未用于普通检索/).textContent).toContain('重新整理')
  expect(writes).toHaveLength(0)
  fireEvent.click(screen.getByText('人工修订或核准现行口径'))
  fireEvent.change(screen.getByLabelText('讨论经过第1句'), { target: { value: '通知允许销售一部在六月试点。' } })
  fireEvent.change(screen.getByLabelText('审核人'), { target: { value: '人事负责人' } })
  expect((screen.getByLabelText(/同时批准现行口径/) as HTMLInputElement).checked).toBe(false)
  fireEvent.click(screen.getByRole('button', { name: '保存人工版本' }))
  await waitFor(() => expect(writes).toHaveLength(1))
  expect(writes[0]).toEqual({ revision: 3, actor: '人事负责人', approve_current: false,
    report: { ...draft, sentences: [{ text: '通知允许销售一部在六月试点。', evidence_ids: [441] }] } })
})

test('case deep link requires an explicit create and passes its evidence case identifier', async () => {
  window.history.replaceState(null, '', '/webui/?tab=topics&case=105#/')
  const writes: Record<string, unknown>[] = []
  mount((url, method, body) => {
    if (url === '/knowledge-conflicts/cases/105') return { left: claim }
    if (url === base && method === 'get') return []
    if (url === base && method === 'post') { writes.push(body!); return topic() }
    if (url === base + '/7') return topic()
    throw new Error('Unexpected route: ' + url)
  })
  const title = await screen.findByLabelText('从案件 #105 创建议题') as HTMLInputElement
  await waitFor(() => expect(title.value).toBe('激励试点 · 试行'))
  expect(writes).toHaveLength(0)
  fireEvent.change(title, { target: { value: '长短期激励的选择历程' } })
  fireEvent.click(screen.getByRole('button', { name: '创建议题' }))
  await screen.findByRole('heading', { name: '整理后的段落' })
  expect(writes).toEqual([{ title: '长短期激励的选择历程', case_id: 105 }])
  expect(window.location.search).toContain('topic=7')
})

test('changing materials targets the selected revision and keeps the old draft out of a pending topic', async () => {
  let item = topic()
  const extra = { ...claim, id: 500, quote: '会议建议讨论自选方案。' }
  const writes: Record<string, unknown>[] = []
  mount((url, method, body) => {
    if (url === base) return [item]
    if (url === base + '/7') return item
    if (url.endsWith('/candidates')) return [extra]
    if (url.endsWith('/members') && method === 'put') {
      writes.push(body!); item = { ...item, revision: 4, members: [claim, extra], draft: null, dirty: true, generation_status: 'queued' }
      return item
    }
    throw new Error('Unexpected route: ' + url)
  })
  await screen.findByRole('heading', { name: '整理后的段落' })
  fireEvent.click(screen.getByText(/议题材料（/))
  fireEvent.click(screen.getByRole('button', { name: '查找相关材料' }))
  fireEvent.click(await screen.findByRole('checkbox', { name: /#500/ }))
  fireEvent.click(screen.getByRole('button', { name: /保存材料选择（2）/ }))
  await screen.findByText('整理稿已排队。')
  expect(writes).toEqual([{ revision: 3, claim_ids: [441, 500] }])
  expect(screen.queryAllByRole('button', { name: '保存人工版本' })).toHaveLength(0)
})

test('the summary comes first, followed by positions with source controls collapsed; reviewers can correct a cited position', async () => {
  const item = topic()
  item.draft = { ...draft,
    focus: { kind: '观点分歧', question: '自选激励还是统一安排？', positions: [
      { label: '试点申请方', text: '建议开放自选。', evidence_ids: [441] },
      { label: '评审方', text: '要求统一安排。', evidence_ids: [441] }
    ] },
    sentences: [{ text: '会上提出两种方案。', evidence_ids: [441] }, { text: '六月获准试点。', evidence_ids: [441] }]
  }
  const writes: Record<string, unknown>[] = []
  mount((url, method, body) => {
    if (url === base) return [item]
    if (url === base + '/7') return item
    if (url.endsWith('/publish') && method === 'post') { writes.push(body!); return { ...item, revision: 4 } }
    throw new Error('Unexpected route: ' + url)
  })
  const rewrite = await screen.findByText('会上提出两种方案。六月获准试点。')
  expect(screen.getAllByRole('heading', { name: '评审方' }).some(el => !el.closest('details'))).toBe(true)
  expect(rewrite.compareDocumentPosition(screen.getByText('自选激励还是统一安排？')) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  const picker = screen.getByText(/议题材料（/).closest('details')!
  expect(rewrite.compareDocumentPosition(picker) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  expect(picker.open).toBe(false)
  expect(screen.getByText('核对主张和逐句原文').closest('details')?.open).toBe(false)
  fireEvent.click(screen.getByText('人工修订或核准现行口径'))
  fireEvent.change(screen.getAllByLabelText('主张说明')[1], { target: { value: '建议由各岗位统一安排。' } })
  fireEvent.change(screen.getByLabelText('审核人'), { target: { value: '审稿员' } })
  fireEvent.click(screen.getByRole('button', { name: '保存人工版本' }))
  await waitFor(() => expect(writes).toHaveLength(1))
  const published = writes[0].report as typeof item.draft
  expect(published?.focus?.positions[1]).toEqual({ label: '评审方', text: '建议由各岗位统一安排。', evidence_ids: [441] })
})

test.each(['move', 'merge'] as const)('corrects a published topic using explicit %s and exact revisions', async action => {
  const first = topic()
  const secondClaim = { ...claim, id: 445, quote: '公司讨论了激励期限。' }
  let source = { ...first, members: [claim, secondClaim] }
  const destination = { ...topic(), id: 9, revision: 11, title: '销售部试点' }
  const stale = { ...topic(), id: 12, title: '已并入的旧稿', merged_into: 9 }
  const writes: Record<string, unknown>[] = []
  mount((url, method, body) => {
    if (url === base) return [source, destination, stale]
    if (url === base + '/7') return source
    if (url === base + '/9') return destination
    if (method === 'post' && url === base + '/7/correct-members') {
      writes.push(body!)
      const event = {
        id: 1, action, source_topic_id: 7, target_topic_id: 9, source_revision: 4, target_revision: 12,
        moved_claim_ids: action === 'move' ? [441] : [441, 445], actor: '审核人', reason: '只在销售部试行', created_at: 88
      }
      source = { ...source, revision: 4, members: action === 'move' ? [secondClaim] : [],
        corrections: [event], merged_into: action === 'merge' ? 9 : null }
      return event
    }
    throw new Error('Unexpected route: ' + url)
  })
  fireEvent.click(await screen.findByText('Correct topic grouping'))
  fireEvent.change(screen.getByLabelText('Destination topic'), { target: { value: '9' } })
  expect(screen.queryByRole('option', { name: /已并入的旧稿/ })).toBeNull()
  fireEvent.change(screen.getByLabelText('Reviewed by'), { target: { value: '审核人' } })
  fireEvent.change(screen.getByLabelText('Reason for correcting the grouping'), { target: { value: '只在销售部试行' } })
  if (action === 'move') {
    const passages = screen.getByRole('group', { name: 'Choose the source passages to move' })
    fireEvent.click(within(passages).getByRole('checkbox', { name: /销售一部可在六月试行自选/ }))
    fireEvent.click(screen.getByRole('button', { name: 'Move 1 selected passages' }))
  } else {
    fireEvent.change(screen.getByLabelText('Correction type'), { target: { value: 'merge' } })
    const submit = screen.getByRole('button', { name: 'Confirm entire-topic merge' }) as HTMLButtonElement
    expect(submit.disabled).toBe(true)
    expect(writes).toHaveLength(0)
    fireEvent.click(screen.getByRole('checkbox', { name: /all 2 passages/ }))
    fireEvent.click(submit)
  }
  await waitFor(() => expect(writes).toEqual([{
    action, target_topic_id: 9, source_revision: 3, target_revision: 11,
    ...(action === 'move' ? { claim_ids: [441] } : {}), actor: '审核人', reason: '只在销售部试行'
  }]))
  await screen.findByText('Grouping corrections')
  if (action === 'merge') {
    await screen.findByText(/This topic has been merged/)
    expect(screen.queryByText('Correct topic grouping')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Open destination topic #9' }))
    await screen.findByRole('heading', { name: '销售部试点' })
  }
})
