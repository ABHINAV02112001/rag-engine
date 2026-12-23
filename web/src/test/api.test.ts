// The typed API client: the session token kept in this tab's sessionStorage and sent as a
// header, refusals carried in the API's own words, and replies checked against their types.
import { afterEach, describe, expect, test, vi } from 'vitest'
import {
  ACCEPTED_EXTENSIONS,
  ApiError,
  UNREACHABLE,
  UNREADABLE,
  askQuestion,
  deleteSession,
  getJob,
  getUsage,
  listFiles,
  startSession,
  MAX_UPLOAD_BYTES,
  TOO_LARGE,
  TYPE_NOT_ACCEPTED,
  refusedBeforeSending,
  storedToken,
  uploadFile,
} from '@/api'
import {
  CAPTURED,
  HOSTILE,
  HOSTILE_REPLIES,
  REFUSAL_REPLIES,
  installFakeApi,
  unlikeTheApi,
  type CapturedReply,
  type FakeReply,
} from './hostile'

const TOKEN_KEY = 'rag-session-token'

type Sent = { method: string; path: string; address: string; token: string | null; body: unknown }

// A fake fetch that records each request's method, path, token header and body, and answers
// from a table of "METHOD /path" keys (a list answers one call each, the last repeated).
function fakeFetch(replies: Record<string, FakeReply | FakeReply[]>) {
  const sent: Sent[] = []
  const count: Record<string, number> = {}
  const fetch = vi.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = new URL(String(input), 'http://localhost')
    const path = url.pathname
    const method = init.method ?? 'GET'
    const key = `${method} ${path}`
    const headers = new Headers(init.headers)
    sent.push({ method, path, address: String(input), token: headers.get('X-Session-Token'), body: init.body })
    const turn = (count[key] = (count[key] ?? 0) + 1) - 1
    const answer = replies[key] ?? { status: 404, body: { detail: 'Not faked.' } }
    const reply = Array.isArray(answer) ? answer[Math.min(turn, answer.length - 1)] : answer
    return new Response(JSON.stringify(reply.body), {
      status: reply.status,
      headers: { 'content-type': 'application/json' },
    })
  })
  vi.stubGlobal('fetch', fetch)
  return sent
}

const SESSION = (token: string): FakeReply => ({
  status: 201,
  body: { token, expires_at: new Date(Date.now() + 86_400_000).toISOString() },
})
const JOB = HOSTILE_REPLIES['GET /jobs/1'] as FakeReply
const file = () => new File(['text'], 'notes.txt', { type: 'text/plain' })

afterEach(() => vi.restoreAllMocks())

describe('the session token', () => {
  test('no session exists until an action asks for one', () => {
    const sent = fakeFetch({})
    expect(storedToken()).toBeNull()
    expect(sent).toEqual([])
  })

  test('the first action starts a session, keeps its token in sessionStorage and sends it as a header', async () => {
    const sent = fakeFetch({
      'POST /sessions': SESSION('token-one'),
      'POST /uploads': { status: 202, body: { job_id: 1, status: 'queued' } },
      'GET /jobs/1': JOB,
    })
    await uploadFile(file())
    await getJob(1)
    expect(sessionStorage.getItem(TOKEN_KEY)).toBe('token-one')
    expect(sent.map(({ method, path, token }) => [method, path, token])).toEqual([
      ['POST', '/sessions', null],
      ['POST', '/uploads', 'token-one'],
      ['GET', '/session', 'token-one'], // the meters
      ['GET', '/jobs/1', 'token-one'],
    ])
  })

  test('a token already in sessionStorage (a reload) is used, and no session is started', async () => {
    sessionStorage.setItem(TOKEN_KEY, 'kept-token')
    const sent = fakeFetch({ 'GET /jobs/1': JOB })
    await getJob(1)
    expect(sent.map(({ path, token }) => [path, token])).toEqual([['/jobs/1', 'kept-token']])
  })

  test('the token is never sent in the address or a cookie', async () => {
    const sent = fakeFetch({ 'POST /sessions': SESSION('secret-token'), 'GET /jobs/1': JOB })
    await getJob(1)
    expect(sent.map(({ address }) => address)).toEqual(['/sessions', '/jobs/1'])
    expect(document.cookie).toBe('')
  })

  test('two actions at once start one session between them', async () => {
    const sent = fakeFetch({ 'POST /sessions': SESSION('shared'), 'GET /jobs/1': JOB })
    await Promise.all([getJob(1), getJob(1)])
    expect(sent.filter(({ path }) => path === '/sessions')).toHaveLength(1)
    expect(sent.filter(({ path }) => path === '/jobs/1').map(({ token }) => token)).toEqual([
      'shared',
      'shared',
    ])
  })

  test('an ended session (401) forgets its token, and the next action starts a new one', async () => {
    const sent = fakeFetch({
      'POST /sessions': [SESSION('old'), SESSION('new')],
      'GET /jobs/1': [{ status: 401, body: { detail: 'Your session has ended.' } }, JOB],
    })
    await expect(getJob(1)).rejects.toMatchObject({ status: 401, message: 'Your session has ended.' })
    expect(storedToken()).toBeNull()
    await getJob(1)
    expect(storedToken()).toBe('new')
    expect(sent.map(({ path, token }) => [path, token])).toEqual([
      ['/sessions', null],
      ['/jobs/1', 'old'],
      ['/sessions', null],
      ['/jobs/1', 'new'],
    ])
  })

  test('any other refusal keeps the token', async () => {
    sessionStorage.setItem(TOKEN_KEY, 'kept')
    fakeFetch({ 'POST /uploads': { status: 429, body: { detail: 'This session has used its 5 files.' } } })
    await expect(uploadFile(file())).rejects.toBeInstanceOf(ApiError)
    expect(storedToken()).toBe('kept')
  })
})

describe('requests and replies', () => {
  test('an upload sends the file as a form field named "file", under its own name', async () => {
    sessionStorage.setItem(TOKEN_KEY, 't')
    const sent = fakeFetch({ 'POST /uploads': { status: 202, body: { job_id: 7, status: 'queued' } } })
    expect(await uploadFile(file())).toEqual({ job_id: 7, status: 'queued' })
    const form = sent[0].body as FormData
    expect((form.get('file') as File).name).toBe('notes.txt')
  })

  test('a question is sent as JSON with its source', async () => {
    sessionStorage.setItem(TOKEN_KEY, 't')
    const sent = fakeFetch({ 'POST /questions': HOSTILE_REPLIES['POST /questions'] as FakeReply })
    const answer = await askQuestion('What is it?', 'sample')
    expect(JSON.parse(sent[0].body as string)).toEqual({ question: 'What is it?', source: 'sample' })
    expect(answer.answer).toBe(HOSTILE.answer)
  })

  test('every reply of the fake API passes its type check, unchanged', async () => {
    sessionStorage.setItem(TOKEN_KEY, 't')
    fakeFetch(HOSTILE_REPLIES as Record<string, FakeReply>)
    expect(await getJob(1)).toEqual(JOB.body)
    expect(await askQuestion('q', 'own')).toEqual(
      (HOSTILE_REPLIES['POST /questions'] as FakeReply).body,
    )
    expect(await deleteSession()).toEqual({ deleted: true })
  })

  test("a refusal carries the API's own reason, exactly", async () => {
    sessionStorage.setItem(TOKEN_KEY, 't')
    fakeFetch({ 'POST /uploads': { status: 400, body: { detail: HOSTILE.uploadRefused } } })
    await expect(uploadFile(file())).rejects.toMatchObject({
      status: 400,
      message: HOSTILE.uploadRefused,
    })
  })

  test('no reply at all becomes the plain "can\'t be reached" sentence, status 0', async () => {
    sessionStorage.setItem(TOKEN_KEY, 't')
    vi.stubGlobal('fetch', vi.fn(async () => Promise.reject(new TypeError('Failed to fetch'))))
    await expect(getJob(1)).rejects.toMatchObject({ status: 0, message: UNREACHABLE })
  })

  test("an error page that is not JSON is never shown: the plain sentence is", async () => {
    sessionStorage.setItem(TOKEN_KEY, 't')
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('<html><a href="https://evil.example">Bad gateway</a></html>', { status: 502 })),
    )
    await expect(getJob(1)).rejects.toMatchObject({ status: 502, message: UNREADABLE })
  })

  test.each([
    ['a missing field', { job_id: 1, file_name: 'a', status: 'done', pages_done: 1, error: null }],
    ['an unknown status', { ...(JOB.body as object), status: 'exploded' }],
    ['a name that is not text', { ...(JOB.body as object), file_name: { html: '<b>' } }],
    ['a negative count', { ...(JOB.body as object), pages_done: -1 }],
    ['not an object', ['a list']],
  ])('a reply with %s is refused as unreadable', async (_, body) => {
    sessionStorage.setItem(TOKEN_KEY, 't')
    fakeFetch({ 'GET /jobs/1': { status: 200, body } })
    await expect(getJob(1)).rejects.toMatchObject({ message: UNREADABLE })
  })

  test('an answer whose passage text is not a string is refused as unreadable', async () => {
    sessionStorage.setItem(TOKEN_KEY, 't')
    const good = (HOSTILE_REPLIES['POST /questions'] as FakeReply).body as { passages: object[] }
    const bad = { ...good, passages: [{ ...good.passages[0], text: 42 }] }
    fakeFetch({ 'POST /questions': { status: 200, body: bad } })
    await expect(askQuestion('q', 'own')).rejects.toMatchObject({ message: UNREADABLE })
  })
})

describe('the delete', () => {
  test('with no session, nothing is sent and none is started', async () => {
    const sent = fakeFetch({})
    expect(await deleteSession()).toBeNull()
    expect(sent).toEqual([])
  })

  test('a delete, done or pending, forgets the token', async () => {
    for (const reply of [
      { status: 200, body: { deleted: true } },
      { status: 202, body: { deleted: false, detail: HOSTILE.deletePending } },
    ]) {
      sessionStorage.setItem(TOKEN_KEY, 'gone')
      const sent = fakeFetch({ 'DELETE /session': reply })
      expect(await deleteSession()).toEqual(reply.body)
      expect(sent[0].token).toBe('gone')
      expect(storedToken()).toBeNull()
    }
  })

  test('a delete that gets no reply keeps the token, to try again', async () => {
    sessionStorage.setItem(TOKEN_KEY, 'still-here')
    vi.stubGlobal('fetch', vi.fn(async () => Promise.reject(new TypeError('Failed to fetch'))))
    await expect(deleteSession()).rejects.toMatchObject({ status: 0 })
    expect(storedToken()).toBe('still-here')
  })
})

describe('the check before sending', () => {
  const sized = (name: string, size = 10) => {
    const file = new File(['x'], name)
    Object.defineProperty(file, 'size', { value: size })
    return file
  }

  // The same names tests/test_api.py gives the API, with the same verdicts.
  test.each(['REPORT.PDF', 'notes.markdown', 'C:\\docs\\  notes.htm', 'a.tar.csv'])(
    '%s is sent',
    (name) => expect(refusedBeforeSending(sized(name))).toBeNull(),
  )

  test.each(['tool.exe', 'README', '.pdf', 'C:\\docs\\.pdf', 'a.pdf.', 'a.p\u200bdf', 'notes.htm\u200b'])(
    '%s is refused for its type',
    (name) => expect(refusedBeforeSending(sized(name))).toBe(TYPE_NOT_ACCEPTED),
  )

  test("the size limit is inclusive, as the API's is", () => {
    expect(refusedBeforeSending(sized('a.pdf', MAX_UPLOAD_BYTES))).toBeNull()
    expect(refusedBeforeSending(sized('a.pdf', MAX_UPLOAD_BYTES + 1))).toBe(TOO_LARGE)
  })

  test.each(ACCEPTED_EXTENSIONS)('a %s file is accepted however long its name', (extension) => {
    for (const length of [196, 197, 200, 240, 500]) {
      expect(refusedBeforeSending(sized('a'.repeat(length) + extension))).toBeNull()
    }
  })

  test('a wrong type is refused however long its name, also where a cut name would end well', () => {
    for (const name of [`${'a'.repeat(240)}.exe`, 'a'.repeat(240), `${'a'.repeat(196)}.pdfxyz`]) {
      expect(refusedBeforeSending(sized(name))).toBe(TYPE_NOT_ACCEPTED)
    }
  })

  test("the file is sent under its whole name", async () => {
    const name = `${'a'.repeat(240)}.txt`
    const sent = fakeFetch({ 'POST /sessions': SESSION('t'), 'POST /uploads': { status: 202, body: { job_id: 1, status: 'queued' } } })
    await uploadFile(new File(['x'], name))
    const body = sent.find((call) => call.path === '/uploads')!.body as FormData
    expect((body.get('file') as File).name).toBe(name)
  })
})

// --- the real API's replies --------------------------------------------------------------------

// Captured from the real app by tests/test_api.py, which fails if the live replies change shape.
// Here each one goes through the client as the real API would send it.
describe("the real API's replies", () => {
  const ENDPOINTS = ['POST /sessions', 'POST /uploads', 'GET /uploads', 'GET /session', 'GET /jobs/{job_id}', 'POST /questions', 'DELETE /session']
  const session = CAPTURED.find((r) => r.endpoint === 'POST /sessions' && r.status === 201)!

  // The captured reply, served at the path the client asks for; a session first, if it needs one.
  function call(reply: CapturedReply): Promise<unknown> {
    const path = reply.endpoint === 'GET /jobs/{job_id}' ? 'GET /jobs/1' : reply.endpoint
    installFakeApi({ 'POST /sessions': session, [path]: { status: reply.status, body: reply.body } })
    if (reply.endpoint === 'POST /sessions') return startSession()
    if (reply.endpoint === 'POST /uploads') return uploadFile(new File(['notes'], 'notes.txt'))
    if (reply.endpoint === 'GET /jobs/{job_id}') return getJob(1)
    if (reply.endpoint === 'GET /session') return startSession().then(() => getUsage())
    if (reply.endpoint === 'GET /uploads') return startSession().then(() => listFiles())
    if (reply.endpoint === 'POST /questions') return askQuestion('A question?', 'own')
    return startSession().then(() => deleteSession())
  }

  test('cover all seven endpoints, each with a reply the client accepts', () => {
    expect(new Set(CAPTURED.map((r) => r.endpoint))).toEqual(new Set(ENDPOINTS))
    for (const endpoint of ENDPOINTS) {
      expect(CAPTURED.some((r) => r.endpoint === endpoint && r.status < 400)).toBe(true)
    }
  })

  const accepted = CAPTURED.filter((r) => r.status < 400).map((r) => [`${r.endpoint} ${r.status} (${r.case})`, r] as const)
  test.each(accepted)('%s is accepted by the client as the API sends it', async (_name, reply) => {
    const result = await call(reply)
    const expected =
      reply.endpoint === 'POST /sessions'
        ? (reply.body as { token: string }).token
        : reply.endpoint === 'GET /uploads'
          ? (reply.body as { uploads: unknown[] }).uploads
          : reply.body
    expect(result).toEqual(expected)
  })

  const refused = CAPTURED.filter((r) => r.status >= 400).map((r) => [`${r.endpoint} ${r.status} (${r.case})`, r] as const)
  test.each(refused)("%s is refused in the API's own words", async (_name, reply) => {
    const error = await call(reply).then(
      () => null,
      (e: unknown) => e,
    )
    expect(error).toBeInstanceOf(ApiError)
    expect(error).toMatchObject({ status: reply.status, message: (reply.body as { detail: string }).detail })
  })

  test('every reply the shared fake API holds has the shape of a real one', () => {
    const fakes = { ...HOSTILE_REPLIES, ...Object.fromEntries(Object.entries(REFUSAL_REPLIES).map(([k, v]) => [`${k} refused`, v])) }
    for (const [name, fake] of Object.entries(fakes)) {
      const key = name.replace(/ refused$/, '')
      expect(unlikeTheApi(key, fake as FakeReply), name).toBeNull()
    }
  })

  test('a fake reply with a field the API does not send, or of another type, is told apart', () => {
    const done = CAPTURED.find((r) => r.case === 'done')!.body as Record<string, unknown>
    expect(unlikeTheApi('GET /jobs/1', { status: 200, body: done })).toBeNull()
    expect(unlikeTheApi('GET /jobs/1', { status: 200, body: { ...done, pages: 3 } })).toMatch(/keys/)
    expect(unlikeTheApi('GET /jobs/1', { status: 200, body: { ...done, pages_done: '3' } })).toMatch(/pages_done is a string/)
    const missing = Object.fromEntries(Object.entries(done).filter(([key]) => key !== 'error'))
    expect(unlikeTheApi('GET /jobs/1', { status: 200, body: missing })).toMatch(/keys/)
    expect(unlikeTheApi('POST /uploads', { status: 200, body: { job_id: 1, status: 'queued' } })).toMatch(/never seen to answer 200/)
    expect(unlikeTheApi('POST /questions', { status: 409, body: { message: 'No.' } })).toMatch(/keys/)
  })
})
