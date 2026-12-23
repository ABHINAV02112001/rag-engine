// The first view and uploading: no session on load, the drop zone, files sent one after another
// with their progress in pages, and every refusal kept in the API's own words until dismissed.
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, test } from 'vitest'
import App from '@/App'
import { FILES_DELETED, MAX_UPLOAD_BYTES, SAMPLE_DOCUMENT, TOO_LARGE, TYPE_NOT_ACCEPTED, UNREACHABLE, UNREADABLE, type JobReply } from '@/api'
import { expectNothingActive, gate, installFakeApi, sessionReply, withoutMeters, type FakeReplies, type FakeReply } from './hostile'

const SESSION = sessionReply()
const queued = (jobId: number): FakeReply => ({ status: 202, body: { job_id: jobId, status: 'queued' } })
const job = (change: Partial<JobReply> = {}): FakeReply => ({
  status: 200,
  body: {
    job_id: 1,
    file_name: 'report.pdf',
    status: 'done',
    pages_done: 3,
    pages_total: 3,
    error: null,
    ...change,
  } satisfies JobReply,
})
const refusal = (status: number, detail: string): FakeReply => ({ status, body: { detail } })

const pdf = (name = 'report.pdf') => new File(['%PDF-1.7'], name, { type: 'application/pdf' })
const row = (name: string) => screen.getByRole('listitem', { name })
const findRow = (name: string) => screen.findByRole('listitem', { name })

function renderApp(replies: FakeReplies) {
  const calls = installFakeApi(replies)
  const user = userEvent.setup()
  render(<App pollMs={1} />)
  const choose = (...files: File[]) => user.upload(screen.getByLabelText('Choose files to upload'), files)
  return { calls, user, choose }
}

describe('the first view', () => {
  test('opening the page starts no session and calls nothing', async () => {
    const { calls } = renderApp({ 'POST /sessions': SESSION })
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(calls).toEqual([])
    expect(sessionStorage.length).toBe(0)
  })

  test('shows the product, the drop zone with the accepted types and limits, and what the app does', () => {
    renderApp({})
    expect(screen.getByRole('heading', { name: 'RAG Engine' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Your documents' })).toBeInTheDocument()
    expect(screen.getByText(/Drop a file here or/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'choose one' })).toBeInTheDocument()
    const types = within(screen.getByRole('list', { name: 'Accepted file types' }))
    expect(types.getAllByRole('listitem').map((item) => item.textContent)).toEqual([
      'PDF',
      'Word',
      'TXT',
      'Markdown',
      'HTML',
      'CSV',
    ])
    expect(screen.getByText('Up to 20 MB and 200 pages a file, 5 files a session.')).toBeInTheDocument()
    expect(screen.getByText('Ask questions about your documents')).toBeInTheDocument()
    expect(screen.queryByRole('list', { name: 'Uploads' })).toBeNull()
  })

  test('says, before anything is uploaded, when the files are deleted, as plain text', () => {
    renderApp({})
    const note = screen.getByText(FILES_DELETED)
    expect(note.tagName).toBe('P')
    expect(note.textContent).toBe(
      'Uploaded files are deleted 24 hours after the session starts, and at once if you press Delete session.',
    )
    expectNothingActive()
  })

  test('names the sample document in what the app does, as plain text', () => {
    renderApp({})
    expect(SAMPLE_DOCUMENT).toBe('NIST AI 100-1, the AI Risk Management Framework')
    const intro = screen.getByText(/The sample document is NIST AI 100-1/)
    expect(intro).toHaveTextContent(`The sample document is ${SAMPLE_DOCUMENT}.`)
    expectNothingActive()
  })

  test('the file picker offers the accepted types and several files at once', () => {
    renderApp({})
    const input = screen.getByLabelText('Choose files to upload')
    expect(input).toHaveAttribute('accept', '.pdf,.docx,.txt,.md,.markdown,.html,.htm,.csv')
    expect(input).toHaveAttribute('multiple')
  })
})

describe('uploading', () => {
  test("the first upload starts the session; the token stays in the tab and goes with each request", async () => {
    const { calls, choose } = renderApp({
      'POST /sessions': SESSION,
      'POST /uploads': queued(1),
      'GET /jobs/1': job(),
    })
    await choose(pdf())
    await waitFor(() => expect(row('report.pdf')).toHaveAttribute('data-phase', 'done'))
    expect(withoutMeters(calls)).toEqual(['POST /sessions', 'POST /uploads', 'GET /jobs/1'])
    expect(sessionStorage.getItem('rag-session-token')).toBe('tab-token')
    const headers = (fetch as unknown as { mock: { calls: [string, RequestInit][] } }).mock.calls.map(
      ([, init]) => new Headers(init.headers).get('X-Session-Token'),
    )
    expect(headers).toEqual([null, 'tab-token', 'tab-token', 'tab-token'])
  })

  test('progress follows the job in pages, then the row shows a check and the page count', async () => {
    const jobs = gate()
    const { choose } = renderApp({
      'POST /sessions': SESSION,
      'POST /uploads': queued(1),
      'GET /jobs/1': jobs.answer,
    })
    await choose(pdf())
    const steps: [Partial<JobReply>, string, number | null][] = [
      [{ status: 'running', pages_done: 0, pages_total: null }, 'Reading the file', null],
      [{ status: 'running', pages_done: 1, pages_total: 3 }, '1 of 3 pages', 33],
      [{ status: 'running', pages_done: 2, pages_total: 3 }, '2 of 3 pages', 67],
    ]
    for (const [state, text, percent] of steps) {
      await waitFor(() => expect(jobs.pending).toBe(1))
      jobs.release(job(state))
      await within(await findRow('report.pdf')).findByText(text)
      const bar = within(row('report.pdf')).getByRole('progressbar', { name: 'Upload progress' })
      if (percent === null) expect(bar).not.toHaveAttribute('aria-valuenow')
      else expect(bar).toHaveAttribute('aria-valuenow', String(percent))
    }
    await waitFor(() => expect(jobs.pending).toBe(1))
    jobs.release(job())
    await waitFor(() => expect(row('report.pdf')).toHaveAttribute('data-phase', 'done'))
    const done = within(row('report.pdf'))
    expect(done.getByText('3 pages')).toBeInTheDocument()
    expect(done.queryByRole('progressbar')).toBeNull()
    expect(done.queryByRole('button', { name: 'Dismiss' })).toBeNull()
  })

  test('while the file is being sent the row says so', async () => {
    const uploads = gate()
    const { choose } = renderApp({ 'POST /sessions': SESSION, 'POST /uploads': uploads.answer, 'GET /jobs/1': job() })
    await choose(pdf())
    await waitFor(() => expect(uploads.pending).toBe(1))
    expect(within(row('report.pdf')).getByText('Uploading')).toBeInTheDocument()
    expect(within(row('report.pdf')).getByRole('progressbar')).not.toHaveAttribute('aria-valuenow')
    uploads.release(queued(1))
    await waitFor(() => expect(row('report.pdf')).toHaveAttribute('data-phase', 'done'))
  })

  test("the row takes the API's name for the file once the job reports it", async () => {
    const { choose } = renderApp({
      'POST /sessions': SESSION,
      'POST /uploads': queued(1),
      'GET /jobs/1': job({ file_name: 'report (stored).pdf', pages_total: 1, pages_done: 1 }),
    })
    await choose(pdf())
    const stored = await findRow('report (stored).pdf')
    expect(within(stored).getByText('1 page')).toBeInTheDocument()
    expect(screen.queryByText('report.pdf')).toBeNull()
  })

  test('a long file name is cut short in its row, with the whole name on hover', async () => {
    const name = `${'a-very-long-file-name-'.repeat(8)}.pdf`
    const { choose } = renderApp({ 'POST /sessions': SESSION, 'POST /uploads': queued(1), 'GET /jobs/1': job({ file_name: name }) })
    await choose(pdf(name))
    const shown = await screen.findByText(name)
    expect(shown).toHaveAttribute('title', name)
    expect(shown).toHaveClass('truncate', 'min-w-0')
  })

  test('several files are queued and sent one after another, in one session', async () => {
    const first = gate()
    const { calls, choose } = renderApp({
      'POST /sessions': SESSION,
      'POST /uploads': [queued(1), queued(2), queued(3)],
      'GET /jobs/1': first.answer,
      'GET /jobs/2': job({ job_id: 2, file_name: 'b.pdf' }),
      'GET /jobs/3': job({ job_id: 3, file_name: 'c.pdf' }),
    })
    await choose(pdf('a.pdf'), pdf('b.pdf'), pdf('c.pdf'))
    await waitFor(() => expect(first.pending).toBe(1))
    expect(calls.filter((call) => call === 'POST /uploads')).toHaveLength(1)
    expect(within(row('b.pdf')).getByText('Waiting')).toBeInTheDocument()
    expect(within(row('c.pdf')).getByText('Waiting')).toBeInTheDocument()
    first.release(job({ file_name: 'a.pdf' }))
    await waitFor(() => expect(row('c.pdf')).toHaveAttribute('data-phase', 'done'))
    expect(withoutMeters(calls)).toEqual([
      'POST /sessions',
      'POST /uploads',
      'GET /jobs/1',
      'POST /uploads',
      'GET /jobs/2',
      'POST /uploads',
      'GET /jobs/3',
    ])
    expect(screen.getAllByRole('listitem', { name: /\.pdf$/ }).map((item) => item.getAttribute('aria-label'))).toEqual([
      'a.pdf',
      'b.pdf',
      'c.pdf',
    ])
  })

  test('files added while one is being read join the end of the queue', async () => {
    const first = gate()
    const { calls, choose } = renderApp({
      'POST /sessions': SESSION,
      'POST /uploads': [queued(1), queued(2)],
      'GET /jobs/1': first.answer,
      'GET /jobs/2': job({ job_id: 2, file_name: 'b.pdf' }),
    })
    await choose(pdf('a.pdf'))
    await waitFor(() => expect(first.pending).toBe(1))
    await choose(pdf('b.pdf'))
    expect(within(row('b.pdf')).getByText('Waiting')).toBeInTheDocument()
    expect(calls.filter((call) => call === 'POST /uploads')).toHaveLength(1)
    first.release(job({ file_name: 'a.pdf' }))
    await waitFor(() => expect(row('b.pdf')).toHaveAttribute('data-phase', 'done'))
  })

  test('a dropped file is sent too', async () => {
    const { calls } = renderApp({ 'POST /sessions': SESSION, 'POST /uploads': queued(1), 'GET /jobs/1': job() })
    fireEvent.drop(screen.getByTestId('drop-zone'), { dataTransfer: { files: [pdf()] } })
    await waitFor(() => expect(row('report.pdf')).toHaveAttribute('data-phase', 'done'))
    expect(calls).toContain('POST /uploads')
  })
})

describe('refusals', () => {
  // The API's own words, as src/api/jobs.py and src/api/sessions.py write them.
  const UPLOAD_REFUSALS: [string, FakeReplies][] = [
    ['a type not accepted', { 'POST /uploads': refusal(400, 'This file type is not accepted. Accepted file types: PDF, Word (.docx), plain text (.txt), Markdown (.md), HTML and CSV.') }],
    ['content not matching its name', { 'POST /uploads': refusal(400, "The file's content does not match its name: it is named as a PDF.") }],
    ['a file too large', { 'POST /uploads': refusal(413, 'The file is too large. The limit is 20 MB.') }],
    ['the files quota', { 'POST /uploads': refusal(429, 'This session has used its 5 files.') }],
    ['an upload already running', { 'POST /uploads': refusal(429, 'A file is still being processed in this session.') }],
    ['the daily spending cap', { 'POST /uploads': refusal(429, 'The demo has reached its spending limit for today. Please come back tomorrow.') }],
    ['the total spending cap', { 'POST /uploads': refusal(429, 'The demo has reached its spending limit and is paused.') }],
    ['too many new sessions', { 'POST /sessions': refusal(429, 'Too many new sessions from your network in the past hour. Please try again later.') }],
    ['the job failing on the page limit', { 'GET /jobs/1': job({ status: 'failed', pages_done: 0, pages_total: null, error: 'The PDF has 250 pages. The limit is 200 pages a file.' }) }],
    ['the job failing on the session pages', { 'GET /jobs/1': job({ status: 'failed', pages_done: 0, error: 'This file would take the session past its 500 PDF pages (120 left).' }) }],
    ['the job failing to embed', { 'GET /jobs/1': job({ status: 'failed', error: 'The file could not be processed this time. Nothing was retried. You can upload it again.' }) }],
  ]

  test.each(UPLOAD_REFUSALS)("%s: the row keeps the API's reason, word for word, until dismissed", async (_, replies) => {
    const { user, choose } = renderApp({
      'POST /sessions': SESSION,
      'POST /uploads': queued(1),
      'GET /jobs/1': job(),
      ...replies,
    })
    const reply = Object.values(replies)[0] as FakeReply
    const reason = (reply.body as { detail?: string; error?: string }).detail ?? (reply.body as JobReply).error!
    await choose(pdf())
    const refused = await findRow('report.pdf')
    await waitFor(() => expect(refused).toHaveAttribute('data-phase', 'refused'))
    expect(within(refused).getByRole('alert').textContent).toBe(reason)
    expect(refused.className).toContain('border-destructive')
    // It stays: nothing takes it away but the visitor.
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(within(row('report.pdf')).getByRole('alert').textContent).toBe(reason)
    await user.click(within(row('report.pdf')).getByRole('button', { name: 'Dismiss' }))
    expect(screen.queryByRole('listitem', { name: 'report.pdf' })).toBeNull()
  })

  // Files built with a size of their own, without filling memory with it.
  const sized = (name: string, size: number) => {
    const file = new File(['x'], name)
    Object.defineProperty(file, 'size', { value: size })
    return file
  }

  test.each([
    ['a type not accepted', sized('tool.exe', 10), TYPE_NOT_ACCEPTED],
    ['no extension', sized('README', 10), TYPE_NOT_ACCEPTED],
    ['only an extension', sized('.pdf', 10), TYPE_NOT_ACCEPTED],
    ['a file over the size limit', sized('big.pdf', MAX_UPLOAD_BYTES + 1), TOO_LARGE],
  ])("%s: refused at once in the API's words, and nothing is sent", async (_, file, reason) => {
    const { calls } = renderApp({ 'POST /sessions': SESSION, 'POST /uploads': queued(1) })
    fireEvent.drop(screen.getByTestId('drop-zone'), { dataTransfer: { files: [file] } })
    const refused = row(file.name)
    expect(refused).toHaveAttribute('data-phase', 'refused')
    expect(within(refused).getByRole('alert').textContent).toBe(reason)
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(calls).toEqual([])
    expect(sessionStorage.length).toBe(0)
  })

  test.each([
    ['exactly the size limit', sized('edge.pdf', MAX_UPLOAD_BYTES)],
    ['an extension in capitals', sized('REPORT.PDF', 10)],
    ['each accepted extension', sized('notes.markdown', 10)],
    ['a name with a folder before it', sized('C:\\docs\\  notes.htm', 10)],
    ['a very long name', sized(`${'a'.repeat(240)}.txt`, 10)],
  ])('%s: sent to the API', async (_, file) => {
    const { calls } = renderApp({ 'POST /sessions': SESSION, 'POST /uploads': queued(1), 'GET /jobs/1': job() })
    fireEvent.drop(screen.getByTestId('drop-zone'), { dataTransfer: { files: [file] } })
    await waitFor(() => expect(calls).toContain('POST /uploads'))
  })

  test('a file refused before sending does not hold up the others', async () => {
    const { calls } = renderApp({ 'POST /sessions': SESSION, 'POST /uploads': queued(1), 'GET /jobs/1': job() })
    fireEvent.drop(screen.getByTestId('drop-zone'), {
      dataTransfer: { files: [sized('tool.exe', 10), pdf()] },
    })
    await waitFor(() => expect(row('report.pdf')).toHaveAttribute('data-phase', 'done'))
    expect(within(row('tool.exe')).getByRole('alert').textContent).toBe(TYPE_NOT_ACCEPTED)
    expect(calls.filter((call) => call === 'POST /uploads')).toHaveLength(1)
  })

  test('a refused file does not stop the queue, and keeps its reason while the next one uploads', async () => {
    const { choose } = renderApp({
      'POST /sessions': SESSION,
      'POST /uploads': [refusal(413, 'The file is too large. The limit is 20 MB.'), queued(2)],
      'GET /jobs/2': job({ job_id: 2, file_name: 'small.pdf' }),
    })
    await choose(pdf('big.pdf'), pdf('small.pdf'))
    await waitFor(() => expect(row('small.pdf')).toHaveAttribute('data-phase', 'done'))
    expect(within(row('big.pdf')).getByRole('alert')).toHaveTextContent('The file is too large. The limit is 20 MB.')
  })

  test('an ended session refuses the files still waiting with its reason, and starts no new session for them', async () => {
    const ended = 'Your session has ended. Reload the page to start a new one.'
    const { calls, choose } = renderApp({
      'POST /sessions': SESSION,
      'POST /uploads': refusal(401, ended),
    })
    await choose(pdf('a.pdf'), pdf('b.pdf'), pdf('c.pdf'))
    for (const name of ['a.pdf', 'b.pdf', 'c.pdf']) {
      await waitFor(() => expect(row(name)).toHaveAttribute('data-phase', 'refused'))
      expect(within(row(name)).getByRole('alert').textContent).toBe(ended)
    }
    expect(calls).toEqual(['POST /sessions', 'POST /uploads'])
    expect(sessionStorage.getItem('rag-session-token')).toBeNull()
  })

  test('an unreachable server, on sending: the plain sentence', async () => {
    const { choose } = renderApp({
      'POST /sessions': SESSION,
      'POST /uploads': () => Promise.reject(new TypeError('Failed to fetch')),
    })
    await choose(pdf())
    expect((await within(await findRow('report.pdf')).findByRole('alert')).textContent).toBe(UNREACHABLE)
  })

  test("a server error page that is not the API's: the plain sentence, never the page", async () => {
    const { choose } = renderApp({
      'POST /sessions': SESSION,
      'POST /uploads': { status: 502, body: '<html>Bad gateway</html>', notTheApi: true },
    })
    await choose(pdf())
    expect((await within(await findRow('report.pdf')).findByRole('alert')).textContent).toBe(UNREADABLE)
  })

  test('a lost connection while the job runs is waited out', async () => {
    const lost = () => Promise.reject(new TypeError('Failed to fetch'))
    let checks = 0
    const { choose } = renderApp({
      'POST /sessions': SESSION,
      'POST /uploads': queued(1),
      'GET /jobs/1': () => (++checks <= 3 ? lost() : Promise.resolve(job())),
    })
    await choose(pdf())
    await waitFor(() => expect(row('report.pdf')).toHaveAttribute('data-phase', 'done'))
    expect(checks).toBe(4)
  })

  test('a connection lost for good ends the row with the plain sentence', async () => {
    let checks = 0
    const { choose } = renderApp({
      'POST /sessions': SESSION,
      'POST /uploads': queued(1),
      'GET /jobs/1': () => {
        checks++
        return Promise.reject(new TypeError('Failed to fetch'))
      },
    })
    await choose(pdf())
    expect((await within(await findRow('report.pdf')).findByRole('alert', {}, { timeout: 3000 })).textContent).toBe(UNREACHABLE)
    expect(checks).toBe(31)
  })
})
