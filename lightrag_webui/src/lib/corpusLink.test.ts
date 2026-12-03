import { afterEach, expect, test } from 'bun:test'
import { batchSettingsFixture } from '@/test/batchControl'
import { useBatchContext } from '@/stores/batchContext'
import { bindCorpusLink, corpusDetailUrl, linkedCorpusBatch, linkedCorpusId } from './corpusLink'

afterEach(() => {
  useBatchContext.getState().select(null)
  window.history.replaceState(null, '', '/')
})

test('a copied case link binds the record to its source batch and entry', () => {
  window.history.replaceState(null, '', '/tenant/webui/?tab=topics&view=review&topic=9#/')
  const workspace = useBatchContext.getState()
  workspace.select(batchSettingsFixture().batch)
  const link = corpusDetailUrl('case', 12)
  expect(link.pathname).toBe('/tenant/webui/')
  expect([...link.searchParams.keys()].sort()).toEqual(['case', 'corpusBatch', 'tab'])
  expect(linkedCorpusBatch(link)).toBe('batch-a')
  window.history.replaceState(null, '', link)
  expect(linkedCorpusId('case')).toBe(12)
  workspace.select(null)
  expect(linkedCorpusId('case')).toBeNull()
  workspace.select(batchSettingsFixture('batch-b').batch)
  expect(linkedCorpusId('case')).toBeNull()
  bindCorpusLink(link, 'batch-b')
  expect(link.search).toBe('?tab=topics&corpusBatch=batch-b')
})

test('opening discussion from batch management selects its batch before reading any topics', () => {
  window.history.replaceState(null, '', '/webui/?tab=topics&corpusBatch=batch-a#/')
  expect(linkedCorpusBatch(new URL(window.location.href))).toBe('batch-a')
  const url = new URL(window.location.href)
  bindCorpusLink(url, '')
  expect(linkedCorpusBatch(url)).toBe('')
})

test('unscoped legacy topic IDs refer to the default workspace', () => {
  window.history.replaceState(null, '', '/webui/?tab=topics&topic=5')
  expect(linkedCorpusId('topic')).toBe(5)
  useBatchContext.getState().select(batchSettingsFixture().batch)
  expect(linkedCorpusId('topic')).toBeNull()
})
