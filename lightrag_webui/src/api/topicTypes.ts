export type TopicClaim = {
  id: number
  subject: string
  predicate: string
  value: string
  scope: string
  quote: string
  file_path: string
  chunk_id: string
  start_offset: number
  context?: string
}

export type TopicSentence = { text: string; evidence_ids: number[] }
export type TopicFocus = {
  question: string
  kind: string
  positions: (TopicSentence & { label: string })[]
}
export type TopicReport = {
  focus?: TopicFocus | null
  sentences: TopicSentence[]
  current: TopicSentence[]
  gaps: string[]
  critique: string[]
}
export type TopicSummary = {
  id: number
  title: string
  revision: number
  merged_into?: number | null
  focus_kind?: string | null
  focus_question?: string | null
}
export type TopicCorrection = {
  id: number
  action: 'move' | 'merge'
  source_topic_id: number
  target_topic_id: number
  source_revision: number
  target_revision: number
  moved_claim_ids: number[]
  actor: string
  reason: string
  created_at: number
}
export type Topic = TopicSummary & {
  corrections?: TopicCorrection[]
  verification_status?: 'verified' | 'needs_review' | 'recorded' | 'unpublished'
  members: TopicClaim[]
  draft: TopicReport | null
  published: TopicReport | null
  dirty: boolean
  published_valid: boolean
  approved_current: boolean
  generation_status: 'queued' | 'running' | 'ready' | 'failed' | 'idle'
  error?: string | null
  history: {
    revision: number; report: TopicReport; actor: string; created_at: number
    approve_current: boolean; valid: boolean
    origin?: 'ai' | 'existing' | 'human'
    current_revision?: number | null
  }[]
}
