import { afterEach, expect, test } from 'bun:test'
import { cleanup, fireEvent, screen, waitFor } from '@testing-library/react'
import { renderWithProviders } from '@/test/render'
import { axiosInstance } from '@/api/lightrag'
import { useSettingsStore } from '@/stores/settings'
import KnowledgeConflictReview from './KnowledgeConflictReview'

const previousAdapter = axiosInstance.defaults.adapter
const previousTab = useSettingsStore.getState().currentTab
afterEach(() => {
  cleanup()
  window.history.replaceState(null, '', '/webui/')
  useSettingsStore.getState().setCurrentTab(previousTab)
  axiosInstance.defaults.adapter = previousAdapter
})

function sample(id: number, subject: string) {
  const claim = { subject, predicate: '额度', quote: '原文中列明住宿限额。', file_path: '制度.md', scope: '', chunk_id: 'chunk-a', start_offset: 0 }
  return { id, status: 'open', history: [], left: { ...claim, id: id + 200, value: '500 元' }, right: { ...claim, id: id + 300, value: '650 元' } }
}
const cases = [sample(105, '住宿费'), sample(106, '交通费')]
const completed = (topic: string) => ({
  status: 'completed', result: {
    recommendation: 'keep_both', rationale: topic + '适用地区不同', missing_evidence: '',
    rounds: [{ role: '条件审查员', argument: '引用的条款适用于两个不同地区。', evidence_ids: [305, 405] }]
  }
})

function mount(debate: (method: string, url: string) => unknown, rows = cases, status: object = { cases: { open: 2 }, jobs: {} }) {
  const writes: string[] = []
  axiosInstance.defaults.adapter = async config => {
    const { url = '', method = 'get' } = config
    let data: unknown
    if (method !== 'get') writes.push(url)
    if (url.endsWith('/status')) data = status
    else if (url.endsWith('/cases')) data = rows
    else if (method === 'post' && url.endsWith('/topic-from-case')) data = { id: 9, generation_status: 'queued' }
    else if (url.endsWith('/topics')) data = url.includes('/105/') ? [{
      id: 7, title: '激励方式', focus_question: '由谁决定激励周期？', focus_kind: '观点分歧',
      summary_text: '会上有代表支持员工自选，另一方提出按岗位确定。'
    }] : []
    else if (url.endsWith('/debate')) data = await debate(method, url)
    else throw new Error('Unexpected route ' + url)
    return { data, status: 200, statusText: 'OK', headers: {}, config }
  }
  renderWithProviders(<KnowledgeConflictReview />)
  return writes
}

test('starting a debate displays the recommendation and cited arguments without submitting a human decision', async () => {
  let started = false
  const writes = mount(method => {
    if (method === 'post') started = true
    return started ? completed('住宿费') : { status: 'none', result: null }
  })
  fireEvent.click(await screen.findByRole('button', { name: '发起辩论' }))
  expect(screen.queryByRole('region', { name: '案件裁决进度' })).toBeNull()
  expect(await screen.findByText('住宿费适用地区不同')).toBeTruthy()
  fireEvent.click(screen.getByText(/查看发言与质询/))
  expect(screen.getByText(/左侧 #305、右侧 #405/)).toBeTruthy()
  expect((screen.getByLabelText('处理方式') as HTMLSelectElement).value).toBe('')
  expect((screen.getByRole('button', { name: '提交人工裁决' }) as HTMLButtonElement).disabled).toBe(true)
  expect(writes).toEqual(['/knowledge-conflicts/cases/105/debate'])
})

test('creates a rewrite directly from the two claims with a clear explanation', async () => {
  const writes = mount(() => completed('交通费'))
  fireEvent.click(await screen.findByRole('button', { name: /#106/ }))
  const button = await screen.findByRole('button', { name: '根据两条原文生成议题整理稿' })
  fireEvent.click(button)
  await waitFor(() => expect(writes).toContain('/knowledge-conflicts/cases/106/topic-from-case'))
  expect(await screen.findByRole('link', { name: '查看议题整理稿' })).toBeTruthy()
})

test('separates the outstanding case queue from extraction and displays exhausted retries without implying active work', async () => {
  const writes = mount(() => ({ status: 'failed', result: null, error: 'ModelError' }), cases, {
    jobs: { running: 3, failed: 1 }, cases: { open: 10, resolved: 8 },
    adjudication: { unassigned: 1, queued: 4, running: 0, awaiting_application: 1, retryable_failed: 1, failed: 2, deferred: 1 }
  })
  const queue = await screen.findByRole('region', { name: '案件裁决进度' })
  for (const label of ['尚未入队 1', '已排队 4', '核对证据中 0', '等待写入裁决 1', '失败可重试 1', '重试已用尽 2', '人工暂缓 1']) {
    expect(queue.textContent).toContain(label)
  }
  expect(screen.getByText(/文档分块检测/).textContent).toContain('运行中 3 · 失败 1')
  expect(screen.getByRole('button', { name: '待处理（10）' })).toBeTruthy()
  expect(screen.getByRole('button', { name: '已裁决（8）' })).toBeTruthy()
  expect(await screen.findByRole('alert')).toHaveTextContent('辩论失败')
  expect(writes).toEqual([])
})

test('presents two same-side claims as a question and links directly to the existing rewrite', async () => {
  window.history.replaceState(null, '', '/webui/?tab=topics&view=review#/')
  const first = sample(105, '支持员工自选的观点')
  first.left.predicate = first.right.predicate = '作用'
  first.left.value = '公司可以了解员工的价值判断'
  first.right.value = '员工可以表达个人意愿'
  mount(() => completed('两种作用可以同时成立，'), [first])
  expect(await screen.findByRole('heading', { name: '同为「支持员工自选的观点」，两处提到的「作用」能否同时成立？' })).toBeTruthy()
  expect(await screen.findByText('建议两条说法并存')).toBeTruthy()
  expect(await screen.findByText('会上有代表支持员工自选，另一方提出按岗位确定。')).toBeTruthy()
  const rewrite = await screen.findByRole('link', { name: '查看改写 · 激励方式' }) as HTMLAnchorElement
  const url = new URL(rewrite.href)
  expect(url.pathname).toBe(window.location.pathname)
  expect(url.searchParams.get('tab')).toBe('topics')
  expect(url.searchParams.get('topic')).toBe('7')
  expect(url.searchParams.has('view')).toBe(false)
  fireEvent.click(screen.getByRole('button', { name: '另建改写议题' }))
  const newTopicUrl = new URL(window.location.href)
  expect(newTopicUrl.searchParams.has('view')).toBe(false)
  expect(newTopicUrl.searchParams.get('case')).toBe('105')
  expect(screen.getByText('查看原文与出处 · #305').closest('details')?.open).toBe(false)
})

test('switching the selected case discards a late response and the previous human decision draft', async () => {
  let deliver: ((result: ReturnType<typeof completed>) => void) | undefined
  mount((_method, url) => url.includes('/105/')
    ? new Promise<ReturnType<typeof completed>>(resolve => { deliver = resolve })
    : completed('交通费'))
  await waitFor(() => expect(deliver).toBeDefined())
  fireEvent.change(screen.getByLabelText('处理人'), { target: { value: '第一案审核员' } })
  fireEvent.click(screen.getByRole('button', { name: /#106/ }))
  await screen.findByText('交通费适用地区不同')
  deliver!(completed('住宿费'))
  await waitFor(() => {
    expect(screen.queryByText('住宿费适用地区不同')).toBeNull()
    expect(screen.getByText('交通费适用地区不同')).toBeTruthy()
    expect((screen.getByLabelText('处理人') as HTMLInputElement).value).toBe('')
  })
})
