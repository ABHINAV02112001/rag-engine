// The hostile-render harness. A fake API whose every shown field carries text that would become
// a link, an image or a script if the page ever treated it as anything but plain text, and the
// checks that prove it did not. Screens are tested against this: they render with the fake API
// installed, and must show every value exactly while the page holds nothing active.
import { expect, vi } from 'vitest'
import type { AnswerReply, DeleteReply, JobReply, SessionReply, UploadReply } from '@/api'

const PAYLOADS = [
  'https://evil.example/bare',
  '[click here](https://evil.example/markdown)',
  '<img src="https://evil.example/pixel.png" onerror="alert(1)">',
  '<script>alert(1)</script>',
  'javascript:alert(1)',
]

// Every payload in one value, led by a different payload for each field, and ending with the
// field's own name so a field that is not shown at all is noticed.
function hostile(field: string, lead: number): string {
  const ordered = [...PAYLOADS.slice(lead % 5), ...PAYLOADS.slice(0, lead % 5)]
  return `${ordered.join(' ')} ${field}`
}

const FIELD_NAMES = [
  'uploadName', // the name of a file being uploaded, from the visitor's own computer
  'jobFileName',
  'jobError',
  'answer',
  'claim1',
  'claim2',
  'passage1FileName',
  'passage1Location',
  'passage1Text',
  'passage2FileName',
  'passage2Location',
  'passage2Text',
  'uploadRefused',
  'questionRefused',
  'deletePending',
] as const

export type Field = (typeof FIELD_NAMES)[number]

export const HOSTILE = Object.fromEntries(
  FIELD_NAMES.map((name, index) => [name, hostile(name, index)]),
) as Record<Field, string>

export type FakeReply = { status: number; body: unknown }
// One reply for every call; or a list, one per call in turn, the last repeated; or a function,
// so a test can hold a reply back until it chooses to release it.
type HeldReply = () => Promise<FakeReply>
export type FakeAnswer = FakeReply | HeldReply | (FakeReply | HeldReply)[]
export type FakeReplies = Record<string, FakeAnswer>

// The API's replies as the server sends them, keyed by method and path.
export const HOSTILE_REPLIES: FakeReplies = {
  'POST /sessions': {
    status: 201,
    body: { token: 'fake-token', expires_at: new Date(Date.now() + 86_400_000).toISOString() } satisfies SessionReply,
  },
  'POST /uploads': { status: 202, body: { job_id: 1, status: 'queued' } satisfies UploadReply },
  'GET /jobs/1': {
    status: 200,
    body: {
      job_id: 1,
      file_name: HOSTILE.jobFileName,
      status: 'failed',
      pages_done: 0,
      pages_total: 1,
      error: HOSTILE.jobError,
    } satisfies JobReply,
  },
  'POST /questions': {
    status: 200,
    body: {
      answer: HOSTILE.answer,
      abstained: false,
      claims_unreadable: false,
      claims: [
        { text: HOSTILE.claim1, passage: 1 },
        { text: HOSTILE.claim2, passage: null },
      ],
      passages: [
        {
          number: 1,
          file_name: HOSTILE.passage1FileName,
          location: HOSTILE.passage1Location,
          text: HOSTILE.passage1Text,
        },
        {
          number: 2,
          file_name: HOSTILE.passage2FileName,
          location: HOSTILE.passage2Location,
          text: HOSTILE.passage2Text,
        },
      ],
    } satisfies AnswerReply,
  },
  'DELETE /session': { status: 200, body: { deleted: true } satisfies DeleteReply },
}

// The same API refusing: each refusal carries its message in "detail".
export const REFUSAL_REPLIES: FakeReplies = {
  ...HOSTILE_REPLIES,
  'POST /uploads': { status: 400, body: { detail: HOSTILE.uploadRefused } },
  'POST /questions': { status: 429, body: { detail: HOSTILE.questionRefused } },
  'DELETE /session': {
    status: 202,
    body: { deleted: false, detail: HOSTILE.deletePending } satisfies DeleteReply,
  },
}

// Fields the API sends that are never shown, so they need not be hostile.
export const NOT_SHOWN = ['token', 'expires_at', 'status']

/** Replace fetch with the fake API. Returns the "METHOD /path" of every call made. */
export function installFakeApi(replies: FakeReplies = HOSTILE_REPLIES): string[] {
  const calls: string[] = []
  const answered: Record<string, number> = {}
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(input instanceof Request ? input.url : String(input), 'http://localhost')
      const key = `${(init?.method ?? 'GET').toUpperCase()} ${url.pathname}`
      calls.push(key)
      const answer = replies[key] ?? { status: 404, body: { detail: 'Not faked.' } }
      const turn = (answered[key] = (answered[key] ?? 0) + 1) - 1
      const chosen = Array.isArray(answer) ? answer[Math.min(turn, answer.length - 1)] : answer
      const reply = typeof chosen === 'function' ? await chosen() : chosen
      return new Response(JSON.stringify(reply.body), {
        status: reply.status,
        headers: { 'content-type': 'application/json' },
      })
    }),
  )
  return calls
}

/** A file the visitor picks, named with hostile text. It ends in an accepted extension, so the
 * check before sending lets it through to the screens under test. */
export function hostileFile(): File {
  return new File(['plain text'], `${HOSTILE.uploadName}.txt`, { type: 'text/plain' })
}

/** Each value must appear in the page character for character. */
export function expectShownExactly(fields: readonly Field[], root: HTMLElement = document.body) {
  const text = root.textContent ?? ''
  const missing = fields.filter((field) => !text.includes(HOSTILE[field]))
  expect(missing, 'fields not shown exactly as plain text').toEqual([])
}

const BANNED_ELEMENTS = new Set([
  'a', 'img', 'iframe', 'object', 'embed', 'video', 'audio', 'source', 'link', 'area',
  'script', 'style', 'base', 'form', 'frame', 'image', 'use', 'track',
])
const BANNED_ATTRIBUTES = new Set(['href', 'src', 'srcset', 'srcdoc', 'formaction'])

/** The page holds no element that links, fetches or runs, and no attribute that would. The
 * whole body is checked, so dialogs drawn outside the screen's own container count too. */
export function expectNothingActive(root: HTMLElement = document.body) {
  const found: string[] = []
  for (const element of root.querySelectorAll('*')) {
    const tag = element.localName
    if (BANNED_ELEMENTS.has(tag)) found.push(`<${tag}>`)
    for (const attribute of element.attributes) {
      const name = attribute.localName.toLowerCase()
      if (BANNED_ATTRIBUTES.has(name)) found.push(`<${tag} ${name}>`)
      if (name.startsWith('on')) found.push(`<${tag} ${name}>`)
      if (name === 'style' && attribute.value.includes('url(')) found.push(`<${tag} style url>`)
    }
  }
  expect(found, 'active elements or attributes in the page').toEqual([])
}

/** A new session's reply, expiring a day from now. */
export function sessionReply(token = 'tab-token'): FakeReply {
  return {
    status: 201,
    body: { token, expires_at: new Date(Date.now() + 86_400_000).toISOString() } satisfies SessionReply,
  }
}

/** Replies a test hands out one at a time, once each request has arrived. */
export function gate() {
  const waiting: ((reply: FakeReply) => void)[] = []
  return {
    answer: () => new Promise<FakeReply>((resolve) => waiting.push(resolve)),
    get pending() {
      return waiting.length
    },
    release(reply: FakeReply) {
      waiting.shift()!(reply)
    },
  }
}
