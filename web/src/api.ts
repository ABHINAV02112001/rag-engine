// The typed client for the API's seven endpoints. The page and the API share one address, so
// every path is relative and no other address is ever called.
//
// The session token lives in this tab's sessionStorage: it survives a reload, is not shared
// with other tabs, and is gone when the tab closes. It travels in the X-Session-Token header,
// never in a cookie, so another website cannot make the browser use it. No session starts until
// the visitor's first action asks for one.
//
// The reply types follow src/api/app.py exactly. Each reply is checked against its type before
// it is used, so a reply of the wrong shape becomes a plain error, never something drawn.
//
// The client also keeps what the page shows about the session (its time left and what it has
// used) and the states the whole page reacts to: the server unreachable, the session ended, a
// spending limit reached. Screens follow these with subscribe and sessionState.

const TOKEN_KEY = 'rag-session-token'
const REQUEST_TIMEOUT_MS = 180_000
const TOKEN_HEADER = 'X-Session-Token'

// Said in our own words only when the API's own cannot be had.
export const UNREACHABLE = "The server can't be reached. Check your connection and try again."
export const UNREADABLE = 'The server sent a reply that could not be read. Please try again.'

export type SessionReply = { token: string; expires_at: string }
export type UploadReply = { job_id: number; status: 'queued' }
export type UsageReply = { expires_at: string; files_used: number; questions_used: number }
export type JobStatus = 'queued' | 'running' | 'done' | 'failed'
export type JobReply = {
  job_id: number
  file_name: string
  status: JobStatus
  pages_done: number
  pages_total: number | null
  error: string | null
}
export type FileListReply = { uploads: JobReply[] }
export type Source = 'own' | 'sample'
export type Claim = { text: string; passage: number | null }
export type Passage = { number: number; file_name: string; location: string; text: string }
export type AnswerReply = {
  answer: string
  abstained: boolean
  claims_unreadable: boolean
  claims: Claim[]
  passages: Passage[]
}
export type DeleteReply = { deleted: true } | { deleted: false; detail: string }

/** A refusal or failure. `message` is the API's own plain reason when it gave one. `status` is
 * the HTTP status, or 0 when no reply came at all. */
export class ApiError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }

  /** The session has ended or its token was refused: a new one starts at the next action. */
  get sessionEnded(): boolean {
    return this.status === 401
  }
}

// --- the check before sending ---------------------------------------------------------------

// The API's own rules (src/api/jobs.py), copied so that an obvious refusal comes at once
// instead of after the upload. The API still checks everything itself and is the authority.
// tests/test_api.py reads these lines and fails if they differ from the API's.
export const ACCEPTED_EXTENSIONS = ['.pdf', '.docx', '.txt', '.md', '.markdown', '.html', '.htm', '.csv']
export const MAX_UPLOAD_MB = 20
export const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 2 ** 20
export const MAX_PDF_PAGES = 200
export const MAX_FILES = 5
export const TYPE_NOT_ACCEPTED = 'This file type is not accepted. Accepted file types: PDF, Word (.docx), plain text (.txt), Markdown (.md), HTML and CSV.'
export const TOO_LARGE = 'The file is too large. The limit is 20 MB.'
// The session's other limits and the spending caps, in the API's words (src/api/sessions.py),
// so the page can show its meters and recognise a cap. Pinned by tests/test_api.py too.
export const MAX_QUESTIONS = 30
// The hours are the API's SESSION_LIFETIME, and the button is the one the page shows.
export const FILES_DELETED = 'Uploaded files are deleted 24 hours after the session starts, and at once if you press Delete session.'
// The sample document the API answers from (its file is NIST.AI.100-1.pdf).
export const SAMPLE_DOCUMENT = 'NIST AI 100-1, the AI Risk Management Framework'
export const FILES_USED = 'This session has used its 5 files.'
export const QUESTIONS_USED = 'This session has used its 30 questions.'
export const DAILY_CAP_REACHED = 'The demo has reached its spending limit for today. Please come back tomorrow.'
export const TOTAL_CAP_REACHED = 'The demo has reached its spending limit and is paused.'

/** The extension of the file's real name, as the API reads it: from the last dot, if that is
 * neither the first nor the last character. The name is never shortened or cleaned first: that
 * can change how it ends. */
function extension(name: string): string {
  const own = name.split(/[\\/]/).pop() ?? ''
  const dot = own.lastIndexOf('.')
  return dot > 0 && dot < own.length - 1 ? own.slice(dot).toLowerCase() : ''
}

/** The API's reason for refusing this file at once, or null if it is to be sent. */
export function refusedBeforeSending(file: File): string | null {
  if (!ACCEPTED_EXTENSIONS.includes(extension(file.name))) return TYPE_NOT_ACCEPTED
  if (file.size > MAX_UPLOAD_BYTES) return TOO_LARGE
  return null
}

// --- the token ------------------------------------------------------------------------------

// Storage can be refused (some private windows); the token then lasts as long as the page.
let tokenInMemory: string | null = null

export function storedToken(): string | null {
  try {
    return sessionStorage.getItem(TOKEN_KEY)
  } catch {
    return tokenInMemory
  }
}

function keepToken(token: string | null) {
  tokenInMemory = token
  try {
    if (token === null) sessionStorage.removeItem(TOKEN_KEY)
    else sessionStorage.setItem(TOKEN_KEY, token)
  } catch {
    // Kept in memory only.
  }
}

// --- what the page shows about the session -------------------------------------------------

const isObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value)
const isString = (value: unknown): value is string => typeof value === 'string'
const isCount = (value: unknown): value is number => Number.isInteger(value) && Number(value) >= 0

/** When the session ends and what it has used, as the API last said. Nothing is counted here,
 * and no copy is kept in the tab: a copy could disagree with the count the API refuses by. */
export type Usage = { expiresAt: string; files: number; questions: number }

export type SessionState = {
  held: boolean // this tab holds a session's token
  usage: Usage | null // null: no session, or the API has not said yet
  unreachable: boolean // the last request got no reply at all
  ended: boolean // the API refused the session's token: it has ended or expired
  capReached: string | null // the API's words for a spending limit reached
}

const startingState = (): SessionState => ({
  held: storedToken() !== null,
  usage: null,
  unreachable: false,
  ended: false,
  capReached: null,
})

let state: SessionState = startingState()
const listeners = new Set<() => void>()

function setState(change: Partial<SessionState>) {
  state = { ...state, ...change }
  for (const listener of listeners) listener()
}

/** For useSyncExternalStore: call `listener` whenever the session state changes. */
export function subscribe(listener: () => void): () => void {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

export function sessionState(): SessionState {
  return state
}

/** Start again from what this tab has kept: the banners cleared. */
export function resetSessionState() {
  state = startingState()
  for (const listener of listeners) listener()
}

export function forgetSession() {
  keepToken(null)
  setState({ held: false, usage: null })
}

// --- checking replies -----------------------------------------------------------------------

type Check<T> = (value: unknown) => value is T

const isBoolean = (value: unknown): value is boolean => typeof value === 'boolean'
const JOB_STATUSES: readonly unknown[] = ['queued', 'running', 'done', 'failed']

const isSession: Check<SessionReply> = (v): v is SessionReply =>
  isObject(v) && isString(v.token) && v.token !== '' && isString(v.expires_at)

const isUsage: Check<UsageReply> = (v): v is UsageReply =>
  isObject(v) &&
  isString(v.expires_at) &&
  !Number.isNaN(Date.parse(v.expires_at)) &&
  isCount(v.files_used) &&
  isCount(v.questions_used)

const isUpload: Check<UploadReply> = (v): v is UploadReply =>
  isObject(v) && isCount(v.job_id) && v.status === 'queued'

const isJob: Check<JobReply> = (v): v is JobReply =>
  isObject(v) &&
  isCount(v.job_id) &&
  isString(v.file_name) &&
  JOB_STATUSES.includes(v.status) &&
  isCount(v.pages_done) &&
  (v.pages_total === null || isCount(v.pages_total)) &&
  (v.error === null || isString(v.error))

const isFileList: Check<FileListReply> = (v): v is FileListReply =>
  isObject(v) && Array.isArray(v.uploads) && v.uploads.every(isJob)

const isClaim = (v: unknown): v is Claim =>
  isObject(v) && isString(v.text) && (v.passage === null || isCount(v.passage))

const isPassage = (v: unknown): v is Passage =>
  isObject(v) &&
  isCount(v.number) &&
  isString(v.file_name) &&
  isString(v.location) &&
  isString(v.text)

const isAnswer: Check<AnswerReply> = (v): v is AnswerReply =>
  isObject(v) &&
  isString(v.answer) &&
  isBoolean(v.abstained) &&
  isBoolean(v.claims_unreadable) &&
  Array.isArray(v.claims) &&
  v.claims.every(isClaim) &&
  Array.isArray(v.passages) &&
  v.passages.every(isPassage)

const isDelete: Check<DeleteReply> = (v): v is DeleteReply =>
  isObject(v) && (v.deleted === true || (v.deleted === false && isString(v.detail)))

// --- requests -------------------------------------------------------------------------------

async function send<T>(
  method: string,
  path: string,
  check: Check<T>,
  { body, token }: { body?: BodyInit; token?: string } = {},
): Promise<T> {
  const headers: Record<string, string> = { Accept: 'application/json' }
  if (token !== undefined) headers[TOKEN_HEADER] = token
  if (typeof body === 'string') headers['Content-Type'] = 'application/json'
  let response: Response
  try {
    // Given up after 180 seconds, above the answer model's own 120-second limit.
    const signal = AbortSignal.timeout(REQUEST_TIMEOUT_MS)
    response = await fetch(path, { method, headers, body, credentials: 'same-origin', signal })
  } catch {
    setState({ unreachable: true })
    throw new ApiError(0, UNREACHABLE)
  }
  if (state.unreachable) setState({ unreachable: false })
  let reply: unknown = undefined
  try {
    reply = await response.json()
  } catch {
    // Not JSON: a proxy's error page, say. Its text is never shown.
  }
  if (!response.ok) {
    const detail = isObject(reply) && isString(reply.detail) ? reply.detail : null
    if (detail === DAILY_CAP_REACHED || detail === TOTAL_CAP_REACHED) setState({ capReached: detail })
    throw new ApiError(response.status, detail ?? UNREADABLE)
  }
  if (!check(reply)) throw new ApiError(response.status, UNREADABLE)
  return reply
}

/** POST /sessions: start a session and keep its token. */
export async function startSession(): Promise<string> {
  const reply = await send('POST', '/sessions', isSession)
  keepToken(reply.token)
  setState({ held: true, usage: { expiresAt: reply.expires_at, files: 0, questions: 0 }, ended: false })
  return reply.token
}

// A session being started, shared so two actions at once do not start two sessions.
let starting: Promise<string> | null = null

/** The kept token, or a new session's if there is none. Called only by an action. */
async function sessionToken(): Promise<string> {
  const token = storedToken()
  if (token !== null) return token
  starting ??= startSession().finally(() => {
    starting = null
  })
  return starting
}

/** Every call made under a session. A 401 means the session has ended: its token is forgotten,
 * so the next action starts a new one. */
async function withSession<T>(
  method: string,
  path: string,
  check: Check<T>,
  body?: BodyInit,
): Promise<T> {
  const token = await sessionToken()
  try {
    return await send(method, path, check, { body, token })
  } catch (error) {
    if (error instanceof ApiError && error.sessionEnded && storedToken() === token) {
      forgetSession()
      setState({ ended: true })
    }
    throw error
  }
}

/** GET /session: when the session ends and what it has used. */
export function getUsage(): Promise<UsageReply> {
  return withSession('GET', '/session', isUsage)
}

let lastAsked = 0

/** Bring the meters up to date with the API's own counts. If it cannot say, they stay as they
 * were; if the session has ended, withSession has said so. */
export async function refreshUsage(): Promise<void> {
  const token = storedToken()
  if (token === null) return
  const asked = ++lastAsked
  try {
    const reply = await getUsage()
    // Only the latest question's answer counts, and only for the session it was asked about.
    if (asked !== lastAsked || storedToken() !== token) return
    setState({
      usage: { expiresAt: reply.expires_at, files: reply.files_used, questions: reply.questions_used },
    })
  } catch {
    // Said above.
  }
}

/** An action that may use up a quota: afterwards, refused or not, the API is asked for its
 * counts. Not when no reply came, or the session has ended: there is nothing to ask then. */
async function thenRefresh<T>(action: Promise<T>): Promise<T> {
  try {
    const reply = await action
    void refreshUsage()
    return reply
  } catch (error) {
    if (error instanceof ApiError && error.status !== 0 && !error.sessionEnded) void refreshUsage()
    throw error
  }
}

/** POST /uploads: send one file; its job runs on the server. */
export async function uploadFile(file: File): Promise<UploadReply> {
  const form = new FormData()
  form.append('file', file, file.name)
  return thenRefresh(withSession('POST', '/uploads', isUpload, form))
}

/** GET /uploads: the session's own files, as the API holds them. With no session there
 * are none to ask for, and none is started to ask. */
export async function listFiles(): Promise<JobReply[]> {
  if (storedToken() === null) return []
  return (await withSession('GET', '/uploads', isFileList)).uploads
}

/** GET /jobs/{id}: the upload job's status and progress in pages. */
export function getJob(jobId: number): Promise<JobReply> {
  return withSession('GET', `/jobs/${encodeURIComponent(jobId)}`, isJob)
}

/** POST /questions: ask about the session's own files, or the sample document. */
export function askQuestion(question: string, source: Source): Promise<AnswerReply> {
  return thenRefresh(withSession('POST', '/questions', isAnswer, JSON.stringify({ question, source })))
}

/** DELETE /session: delete the session's files and rows. With no session there is nothing to
 * delete, and none is started for it. */
export async function deleteSession(): Promise<DeleteReply | null> {
  const token = storedToken()
  if (token === null) return null
  try {
    const reply = await send('DELETE', '/session', isDelete, { token })
    forgetSession() // deleted, or ended with the delete to follow: the token stops working
    setState({ ended: false })
    return reply
  } catch (error) {
    // An ended session is gone already; any other failure keeps the token, to try again.
    if (error instanceof ApiError && error.sessionEnded) {
      forgetSession()
      setState({ ended: true })
    }
    throw error
  }
}
