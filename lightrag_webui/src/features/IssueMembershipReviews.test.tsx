import { afterEach, expect, test } from 'bun:test'
import { cleanup, fireEvent, screen, waitFor } from '@testing-library/react'
import { axiosInstance } from '@/api/lightrag'
import { renderWithProviders } from '@/test/render'
import IssueMembershipReviews from './IssueMembershipReviews'

const originalAdapter = axiosInstance.defaults.adapter
const route = '/knowledge-conflicts/issue-reviews'
const review = {
  id: 17,
  claim: { id: 204, quote: '允许先征询意见。', file_path: '纪要.md', chunk_id: 'chunk-01', doc_id: 'A' },
  reason: '适用对象不明确。',
  candidates: [{ id: 2, title: '公司激励期限' }, { id: 8, title: '销售试点' }]
}

afterEach(() => {
  cleanup()
  axiosInstance.defaults.adapter = originalAdapter
})

test.each([
  { choice: 'Assign to 公司激励期限', expected: 2 },
  { choice: 'Keep as a separate passage', expected: null }
])('a reviewer can choose $choice after opening the original passage', async ({ choice, expected }) => {
  const calls: unknown[] = []
  let reads = 0
  let updates = 0
  axiosInstance.defaults.adapter = async config => {
    let data
    if (config.method === 'get' && config.url === route) {
      data = reads++ ? [] : [review]
    } else if (config.method === 'post' && config.url === route + '/17/decision') {
      calls.push(JSON.parse(config.data))
      data = { id: 17, status: 'reviewed' }
    } else throw new Error('Unexpected request')
    return { config, status: 200, statusText: 'OK', headers: {}, data }
  }
  renderWithProviders(<IssueMembershipReviews onReviewed={() => { updates++ }} />)
  expect(reads).toBe(0)
  fireEvent.click(screen.getByRole('button', { name: /Confirm where passages belong/ }))
  await screen.findByText(review.claim.quote)
  expect(screen.getByText('纪要.md · chunk-01').textContent).toContain('纪要')
  expect(calls).toHaveLength(0)
  fireEvent.click(screen.getByRole('button', { name: choice }))
  await waitFor(() => expect(calls).toEqual([{ issue_id: expected }]))
  await screen.findByText('No passages awaiting assignment.')
  expect(updates).toBe(1)
  expect(reads).toBe(2)
})
