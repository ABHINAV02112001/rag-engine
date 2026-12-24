// The session's parts of the page: the meters, a limit reached disabling its control with the
// reason on hover, the banners (server unreachable, spending limit, session ended or expired),
// and the delete flow, a delete during an upload included.
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, test, vi } from 'vitest'
import App from '@/App'
import {
  DAILY_CAP_REACHED,
  FILES_DELETED,
  FILES_USED,
  QUESTIONS_USED,
  TOTAL_CAP_REACHED,
  UNREACHABLE,
  resetSessionState,
  type JobReply,
} from '@/api'
import { EXAMPLES } from '@/components/Ask'
import { NOT_LISTED } from '@/components/Documents'
import { DELETED, SESSION_ENDED } from '@/components/Session'
import { NO_FILES, gate, inUse, installFakeApi, sessionReply, withoutMeters, type FakeReplies, type FakeReply } from './hostile'

const queued: FakeReply = { status: 202, body: { job_id: 1, status: 'queued' } }
const job = (change: Partial<JobReply> = {}): FakeReply => ({
  status: 200,
  body: { job_id: 1, file_name: 'a.pdf', status: 'done', pages_done: 1, pages_total: 1, error: null, ...change },
})
const answer: FakeReply = {
  status: 200,
  body: { answer: 'An answer.', abstained: false, claims_unreadable: false, claims: [], passages: [] },
}
const refusal = (status: number, detail: string): FakeReply => ({ status, body: { detail } })
const pdf = (name = 'a.pdf') => new File(['%PDF'], name, { type: 'application/pdf' })
const DELETE_PENDING =
  'A file is still being processed. Your session has ended now, and your files will be removed once that upload finishes: at most ten minutes after it.'

const ENDED = 'Your session has ended. Reload the page to start a new one.'

/** A session this tab already holds, as after a reload: its token, and nothing else. */
function heldSession() {
  sessionStorage.setItem('rag-session-token', 'held-token')
  resetSessionState()
}

function renderApp(replies: FakeReplies = {}) {
  const calls = installFakeApi({ 'POST /sessions': sessionReply(), 'GET /uploads': NO_FILES, 'GET /session': inUse(), ...replies })
  const user = userEvent.setup()
  render(<App pollMs={1} />)
  const upload = (...files: File[]) => user.upload(screen.getByLabelText('Choose files to upload'), files)
  const ask = async (text = 'q') => {
    await user.type(screen.getByRole('textbox', { name: 'Your question' }), text)
    await user.click(screen.getByRole('button', { name: 'Ask' }))
    await waitFor(() => expect(screen.getByRole('button', { name: /^(Ask|Working…)$/ })).toHaveTextContent('Ask'))
  }
  return { calls, user, upload, ask }
}

const meter = (name: string) => screen.getByRole('group', { name: new RegExp(`^${name}: `) })
const findMeter = (name: string) => screen.findByRole('group', { name })
const deleteButton = () => screen.getByRole('button', { name: 'Delete session' })

describe('the meters', () => {
  test('none before a session; after the first upload: files, questions and the time left', async () => {
    const { upload } = renderApp({ 'POST /uploads': queued, 'GET /jobs/1': job(), 'GET /session': inUse(1, 0, 1439) })
    expect(screen.queryByRole('group', { name: /^Files: / })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Delete session' })).toBeNull()
    await upload(pdf())
    await waitFor(() => expect(meter('Files')).toHaveAccessibleName('Files: 1 of 5'))
    expect(meter('Questions')).toHaveAccessibleName('Questions: 0 of 30')
    expect(screen.getByText('23 h left')).toBeInTheDocument()
    expect(within(meter('Files')).getByRole('progressbar')).toHaveAttribute('aria-valuenow', '20')
    expect(deleteButton()).toBeEnabled()
    expect(FILES_DELETED).toContain(`press ${deleteButton().textContent}.`) // the note names this button
    expect(screen.getByText(FILES_DELETED)).toBeInTheDocument() // and stays once there is a session
  })

  test("the meters show the API's counts, asked for again after each upload and question, refused or not", async () => {
    heldSession()
    const { upload, ask } = renderApp({
      // Numbers no counting in the browser would give: another tab, say, uses the session too.
      'GET /session': [inUse(1, 4), inUse(3, 4), inUse(3, 9), inUse(3, 12)],
      'POST /uploads': queued,
      'GET /jobs/1': job({ status: 'failed', error: 'The file could not be processed.' }),
      'POST /questions': [answer, refusal(429, 'Please wait a few seconds between questions.')],
    })
    expect(await findMeter('Files: 1 of 5')).toBeInTheDocument()
    expect(meter('Questions')).toHaveAccessibleName('Questions: 4 of 30')
    await upload(pdf())
    expect(await findMeter('Files: 3 of 5')).toBeInTheDocument()
    await ask()
    expect(await findMeter('Questions: 9 of 30')).toBeInTheDocument()
    await ask()
    expect(await findMeter('Questions: 12 of 30')).toBeInTheDocument()
    // No copy is kept in the tab, only the token.
    expect(Object.keys(sessionStorage)).toEqual(['rag-session-token'])
  })

  test('a late answer about the counts never replaces a newer one', async () => {
    heldSession()
    const counts = gate()
    const { ask } = renderApp({ 'GET /session': counts.answer, 'POST /questions': answer })
    await waitFor(() => expect(counts.pending).toBe(1))
    await ask()
    await waitFor(() => expect(counts.pending).toBe(2))
    const [first, second] = [inUse(0, 0), inUse(0, 1)]
    // Released in the wrong order: the newer one first.
    const releaseFirst = counts.takeFirst()
    act(() => counts.release(second))
    expect(await findMeter('Questions: 1 of 30')).toBeInTheDocument()
    act(() => releaseFirst(first))
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(meter('Questions')).toHaveAccessibleName('Questions: 1 of 30')
  })

  test('when the counts cannot be had: no meters, but the session can still be deleted', async () => {
    heldSession()
    renderApp({ 'GET /session': refusal(500, 'Something went wrong on the server. Please try again later.') })
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(screen.queryByRole('group', { name: /^Files: / })).toBeNull()
    expect(deleteButton()).toBeEnabled()
  })

  test('the time left', async () => {
    heldSession()
    renderApp({ 'GET /session': inUse(3, 7, 45.5) })
    expect(await screen.findByText('45 min left')).toBeInTheDocument()
  })
})

describe('the end of a session', () => {
  test('half a minute left is not over: the page says so and stays in use', async () => {
    heldSession()
    renderApp({ 'GET /session': inUse(1, 1, 0.5) })
    expect(await screen.findByText('Less than a minute left')).toBeInTheDocument()
    expect(screen.queryByText(SESSION_ENDED)).toBeNull()
    expect(screen.getByRole('textbox', { name: 'Your question' })).toBeEnabled()
    expect(deleteButton()).toBeEnabled()
  })

  test("a clock that runs ahead does not end it: only the API's word does", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    try {
      heldSession()
      const { calls } = renderApp({ 'GET /session': [inUse(1, 1, -5), inUse(1, 1, -5), refusal(401, ENDED)] })
      expect(await screen.findByText('Less than a minute left')).toBeInTheDocument()
      expect(screen.getByRole('textbox', { name: 'Your question' })).toBeEnabled()
      for (let round = 0; round < 4 && screen.queryByText(SESSION_ENDED) === null; round++) {
        await act(() => vi.advanceTimersByTimeAsync(30_000))
      }
      expect(screen.getByText(SESSION_ENDED)).toBeInTheDocument()
      expect(calls.filter((call) => call === 'GET /session')).toHaveLength(3)
      expect(sessionStorage.length).toBe(0)
    } finally {
      vi.useRealTimers()
    }
  })
})

// The page as a browser opens it: every module loaded afresh, so the client reads the token the
// tab kept as it loads, with no help from the test. resetSessionState, used by the tests above,
// reads it again later, and so cannot show a fault in that first reading.
describe('the assembled page, opened as a browser opens it', () => {
  async function openPage() {
    cleanup()
    vi.resetModules()
    const { default: Page } = await import('@/App')
    render(<Page pollMs={1} />)
    return within(screen.getByRole('banner'))
  }

  test('no meters and no delete button before a session; all of them after an upload and after a reload', async () => {
    const calls = installFakeApi({
      'POST /sessions': sessionReply(),
      'POST /uploads': queued,
      'GET /jobs/1': job(),
      'GET /uploads': { status: 200, body: { uploads: [job().body] } },
      'GET /session': inUse(1, 0, 1439),
    })
    const expectSessionBar = async (topBar: Awaited<ReturnType<typeof openPage>>) => {
      expect(await topBar.findByRole('group', { name: 'Files: 1 of 5' })).toBeVisible()
      expect(topBar.getByRole('group', { name: 'Questions: 0 of 30' })).toBeVisible()
      expect(topBar.getByText('23 h left')).toBeVisible()
      expect(topBar.getByRole('button', { name: 'Delete session' })).toBeEnabled()
    }

    const opened = await openPage()
    expect(opened.queryAllByRole('group')).toEqual([])
    expect(opened.queryByText(/left$/)).toBeNull()
    expect(opened.queryByRole('button', { name: 'Delete session' })).toBeNull()

    await userEvent.upload(screen.getByLabelText('Choose files to upload'), pdf())
    await expectSessionBar(opened)

    await expectSessionBar(await openPage()) // a reload
    expect(await screen.findByRole('listitem', { name: 'a.pdf' })).toHaveAttribute('data-phase', 'done')
    expect(calls.filter((call) => call === 'POST /sessions')).toHaveLength(1)
  })

  test('a session that ended while the page was closed: the banner, then "Start again" and a new one', async () => {
    heldSession()
    const calls = installFakeApi({
      'POST /sessions': sessionReply(),
      'POST /questions': answer,
      'GET /uploads': refusal(401, ENDED),
      'GET /session': [refusal(401, ENDED), inUse(0, 1)],
    })
    await openPage()
    expect(await screen.findByText(SESSION_ENDED)).toBeInTheDocument()
    expect(screen.getByRole('textbox', { name: 'Your question' })).toBeDisabled()
    expect(sessionStorage.length).toBe(0)
    calls.length = 0
    await userEvent.click(screen.getByRole('button', { name: 'Start again' }))
    expect(screen.queryByText(SESSION_ENDED)).toBeNull()
    expect(screen.getByRole('button', { name: 'choose one' })).toBeEnabled()
    expect(calls).toEqual([])
    await userEvent.type(screen.getByRole('textbox', { name: 'Your question' }), 'q')
    await userEvent.click(screen.getByRole('button', { name: 'Ask' }))
    expect(await screen.findByText('An answer.')).toBeInTheDocument()
    expect(withoutMeters(calls)).toEqual(['POST /sessions', 'POST /questions'])
  })

  test('limits already used up before a reload still disable their controls', async () => {
    heldSession()
    installFakeApi({ 'GET /uploads': NO_FILES, 'GET /session': inUse(5, 30) })
    await openPage()
    await waitFor(() => expect(screen.getByRole('button', { name: 'choose one' })).toBeDisabled())
    expect(screen.getByRole('textbox', { name: 'Your question' })).toBeDisabled()
  })
})

describe('the file list of a page opened again', () => {
  const files = (...uploads: FakeReply[]): FakeReply => ({ status: 200, body: { uploads: uploads.map((u) => u.body) } })
  const row = (name: string) => screen.findByRole('listitem', { name })

  test('comes from the API: stored files are done, one still being read is followed, then new ones are sent', async () => {
    heldSession()
    const jobs = gate()
    const { upload, calls } = renderApp({
      'GET /uploads': files(
        job({ job_id: 7, file_name: 'stored.pdf', pages_done: 12, pages_total: 12 }),
        job({ job_id: 1, file_name: 'slow.pdf', status: 'running', pages_done: 3, pages_total: 9 }),
      ),
      'GET /jobs/1': jobs.answer,
      'POST /uploads': { status: 202, body: { job_id: 2, status: 'queued' } },
      'GET /jobs/2': job({ job_id: 2, file_name: 'new.pdf' }),
    })
    expect(await row('stored.pdf')).toHaveTextContent('12 pages')
    expect(await row('slow.pdf')).toHaveTextContent('3 of 9 pages')
    await upload(pdf('new.pdf'))
    expect(await row('new.pdf')).toHaveAttribute('data-phase', 'waiting')
    expect(calls).not.toContain('POST /uploads')
    act(() => jobs.release(job({ file_name: 'slow.pdf', pages_done: 9, pages_total: 9 })))
    await waitFor(async () => expect(await row('new.pdf')).toHaveAttribute('data-phase', 'done'))
    expect(await row('slow.pdf')).toHaveAttribute('data-phase', 'done')
    // The browser keeps the token only, never a copy of the list.
    expect(Object.keys(sessionStorage)).toEqual(['rag-session-token'])
  })

  test('a list that cannot be had says so, and uploading still works', async () => {
    heldSession()
    const { upload } = renderApp({
      'GET /uploads': refusal(500, 'Something went wrong on the server. Please try again later.'),
      'POST /uploads': queued,
      'GET /jobs/1': job(),
    })
    expect(await screen.findByText(NOT_LISTED)).toBeInTheDocument()
    await upload(pdf())
    await waitFor(async () => expect(await row('a.pdf')).toHaveAttribute('data-phase', 'done'))
  })

  test('a session the API has ended: its banner, and a file already waiting is not sent into a new one', async () => {
    heldSession()
    const list = gate()
    const { upload, calls } = renderApp({ 'GET /uploads': list.answer })
    await upload(pdf())
    act(() => list.release(refusal(401, 'Your session has ended. Reload the page to start a new one.')))
    expect(await screen.findByText(SESSION_ENDED)).toBeInTheDocument()
    expect(await row('a.pdf')).toHaveAttribute('data-phase', 'refused')
    expect(screen.queryByText(NOT_LISTED)).toBeNull()
    expect(withoutMeters(calls)).toEqual(['GET /uploads'])
  })
})

describe('what makes way once the visitor has begun', () => {
  const opening = () => screen.queryByRole('heading', { name: 'Answers you can check against the source.' })
  const sample = () => screen.queryByRole('button', { name: 'Try the sample document' })
  const examples = () => screen.queryByRole('list', { name: 'Example questions' })
  const box = () => screen.getByRole('textbox', { name: 'Your question' })

  test('the opening words go with the first letter of a question, and stay gone; the sample stays', async () => {
    const { user, calls } = renderApp()
    expect(opening()).toBeInTheDocument()
    await user.type(box(), ' ')
    expect(opening()).toBeInTheDocument()
    await user.type(box(), 'q')
    expect(opening()).toBeNull()
    expect(box()).toHaveFocus()
    await user.clear(box())
    expect(opening()).toBeNull()
    expect(sample()).toBeInTheDocument()
    expect(calls).toEqual([])
  })

  test('the box being written in is kept in view when the opening words above it go', async () => {
    const { user } = renderApp()
    const keepInView = vi.fn()
    box().scrollIntoView = keepInView // the tests' browser has no scrolling of its own
    await user.type(box(), 'qu')
    expect(keepInView).toHaveBeenCalledExactlyOnceWith({ block: 'nearest' })
  })

  test('an example question counts as text in the box', async () => {
    const { user } = renderApp()
    await user.click(screen.getByRole('button', { name: EXAMPLES[1] }))
    expect(opening()).toBeNull()
  })

  test('both go once the API has taken a file, before it is read and before any answer', async () => {
    const [sending, reading] = [gate(), gate()]
    const { upload } = renderApp({ 'POST /uploads': sending.answer, 'GET /jobs/1': reading.answer })
    await upload(pdf())
    await waitFor(() => expect(sending.pending).toBe(1))
    expect(opening()).toBeInTheDocument()
    expect(sample()).toBeInTheDocument()
    act(() => sending.release(queued))
    await waitFor(() => expect(opening()).toBeNull())
    expect(sample()).toBeNull()
    expect(examples()).toBeNull()
    await waitFor(() => expect(reading.pending).toBe(1))
    act(() => reading.release(job()))
    await waitFor(() => expect(screen.getByRole('listitem', { name: 'a.pdf' })).toHaveAttribute('data-phase', 'done'))
    expect(sample()).toBeNull()
  })

  test('a refused file moves nothing', async () => {
    const { upload } = renderApp({ 'POST /uploads': refusal(429, 'Another file is still being processed. Please wait for it.') })
    await upload(pdf())
    await waitFor(() => expect(screen.getByRole('listitem', { name: 'a.pdf' })).toHaveAttribute('data-phase', 'refused'))
    expect(opening()).toBeInTheDocument()
    expect(sample()).toBeInTheDocument()
  })

  test('the sample comes back when the only file could not be processed; the opening words do not', async () => {
    const reading = gate()
    const { upload } = renderApp({ 'POST /uploads': queued, 'GET /session': inUse(1, 0), 'GET /jobs/1': reading.answer })
    await upload(pdf())
    await waitFor(() => expect(sample()).toBeNull())
    await waitFor(() => expect(reading.pending).toBe(1))
    act(() => reading.release(job({ status: 'failed', error: 'The file could not be processed.' })))
    await waitFor(() => expect(sample()).toBeInTheDocument())
    expect(opening()).toBeNull()
  })

  test('a page opened again with a file shows neither, not even before the list arrives', async () => {
    heldSession()
    const list = gate()
    renderApp({ 'GET /uploads': list.answer, 'GET /session': inUse(1, 0) })
    expect(opening()).toBeNull()
    expect(sample()).toBeNull()
    await waitFor(() => expect(list.pending).toBe(1))
    act(() => list.release({ status: 200, body: { uploads: [job().body] } }))
    expect(await screen.findByRole('listitem', { name: 'a.pdf' })).toBeInTheDocument()
    expect(sample()).toBeNull()
  })

  test('a page opened again with no file shows the sample', async () => {
    heldSession()
    renderApp()
    await waitFor(() => expect(sample()).toBeInTheDocument())
    expect(opening()).toBeNull()
  })

  test('deleting the session, and its files with it, brings both back', async () => {
    heldSession()
    const { user } = renderApp({
      'GET /uploads': { status: 200, body: { uploads: [job().body] } },
      'DELETE /session': { status: 200, body: { deleted: true } },
    })
    await screen.findByRole('listitem', { name: 'a.pdf' })
    expect(sample()).toBeNull()
    await user.click(deleteButton())
    await user.click(screen.getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(opening()).toBeInTheDocument())
    expect(sample()).toBeInTheDocument()
  })
})

// The tests' browser draws nothing, so these pin the styles that keep the layout in place, not
// the layout itself. Whether it looks right, at 390 pixels above all, only a real browser shows.
describe('styles the layout depends on', () => {
  test('the panels keep their widths whatever they hold, and long words break', () => {
    renderApp()
    const panels = screen.getByRole('main').parentElement!
    expect(panels).toHaveClass('grid-cols-1', 'lg:grid-cols-[minmax(0,1fr)_minmax(0,2fr)]', 'wrap-anywhere')
    expect(screen.getByRole('main').firstElementChild).toHaveClass('min-w-0')
  })

  test('the longest example wraps inside its chip', () => {
    renderApp()
    for (const chip of within(screen.getByRole('list', { name: 'Example questions' })).getAllByRole('button')) {
      expect(chip).toHaveClass('whitespace-normal', 'max-w-full', 'h-auto')
      expect(chip).not.toHaveClass('whitespace-nowrap', 'h-6')
    }
  })

  test('the Delete button in the dialog is solid red with white text, in light and dark', async () => {
    heldSession()
    const { user } = renderApp()
    await user.click(deleteButton())
    const button = screen.getByRole('button', { name: 'Delete' })
    expect(button).toHaveClass('bg-red-600', 'dark:bg-red-600', 'text-white')
    expect(button.className).not.toMatch(/bg-destructive|text-destructive/)
  })

  test('each meter stays on one line, and the meters and the delete button wrap as whole pieces', async () => {
    heldSession()
    renderApp({ 'GET /session': inUse(5, 30) })
    await findMeter('Files: 5 of 5')
    for (const name of ['Files', 'Questions']) {
      expect(within(meter(name)).getByText(/ of /)).toHaveClass('whitespace-nowrap')
      expect(meter(name)).not.toHaveClass('w-24')
    }
    expect(meter('Files').parentElement).toHaveClass('flex-wrap')
    expect(deleteButton().parentElement).toHaveClass('flex-wrap')
  })

  test('on a phone the top bar has two rows: the name with the delete button, then the meters', async () => {
    heldSession()
    renderApp({ 'GET /session': inUse(1, 0) })
    const meters = (await findMeter('Files: 1 of 5')).parentElement!
    expect(deleteButton().parentElement).toHaveClass('max-sm:contents')
    expect(meters).toHaveClass('max-sm:order-last', 'max-sm:w-full')
    expect(deleteButton()).toHaveTextContent('Delete session') // whole: the deletion notice names it
  })
})

describe('limits reached', () => {
  test('five files: the meter is full and the drop zone is disabled, with the reason', async () => {
    heldSession()
    const { calls } = renderApp({ 'GET /session': inUse(5, 0) })
    await findMeter('Files: 5 of 5')
    expect(within(meter('Files')).getByRole('progressbar')).toHaveAttribute('aria-valuenow', '100')
    const zone = screen.getByTestId('drop-zone')
    expect(zone).toHaveAttribute('aria-disabled', 'true')
    expect(zone).toHaveAttribute('title', FILES_USED)
    expect(within(zone).getByText(FILES_USED)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'choose one' })).toBeDisabled()
    fireEvent.drop(zone, { dataTransfer: { files: [pdf()] } })
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(withoutMeters(calls)).toEqual(['GET /uploads']) // the list, and no upload
    expect(screen.queryByRole('list', { name: 'Uploads' })).toBeNull()
  })

  test('thirty questions: the meter is full and asking is disabled, with the reason', async () => {
    heldSession()
    renderApp({ 'GET /session': inUse(0, 30) })
    await findMeter('Questions: 30 of 30')
    expect(within(meter('Questions')).getByRole('progressbar')).toHaveAttribute('aria-valuenow', '100')
    expect(screen.getByRole('region', { name: 'Ask a question' })).toHaveAttribute('title', QUESTIONS_USED)
    expect(screen.getByRole('textbox', { name: 'Your question' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Try the sample document' })).toBeDisabled()
    // The reason on hover: a disabled button ignores the pointer, so what holds it must say why.
    for (const name of ['Try the sample document', EXAMPLES[0], EXAMPLES[1], EXAMPLES[2]]) {
      const button = screen.getByRole('button', { name })
      expect(button).toBeDisabled()
      expect(button.closest('[title]')).toHaveAttribute('title', QUESTIONS_USED)
    }
    // Uploading is a separate limit, still open.
    expect(screen.getByRole('button', { name: 'choose one' })).toBeEnabled()
  })
})

describe('banners', () => {
  test.each([DAILY_CAP_REACHED, TOTAL_CAP_REACHED])(
    'a spending limit (%s): a banner across the top, and uploading and asking disabled',
    async (cap) => {
      heldSession()
      const { ask } = renderApp({ 'POST /questions': refusal(429, cap) })
      await ask()
      const banners = screen.getAllByRole('alert').filter((alert) => alert.textContent === cap)
      expect(banners.length).toBeGreaterThanOrEqual(1)
      expect(screen.getByRole('textbox', { name: 'Your question' })).toBeDisabled()
      expect(screen.getByTestId('drop-zone')).toHaveAttribute('title', cap)
    },
  )

  test("the server unreachable: a banner, gone with the next reply", async () => {
    heldSession()
    const { ask } = renderApp({
      'POST /questions': [() => Promise.reject(new TypeError('Failed to fetch')), answer],
    })
    await ask()
    expect(screen.getAllByRole('alert').map((alert) => alert.textContent)).toContain(UNREACHABLE)
    await ask()
    await screen.findByText('An answer.')
    expect(screen.queryAllByRole('alert')).toEqual([])
  })

  test('a session ended (401): the banner with "Start again", the controls disabled, then a fresh start', async () => {
    heldSession()
    const ended = 'Your session has ended. Reload the page to start a new one.'
    const { user, ask, calls } = renderApp({ 'POST /questions': [refusal(401, ended), answer] })
    await ask()
    expect(await screen.findByText(SESSION_ENDED)).toBeInTheDocument()
    expect(screen.queryByRole('group', { name: /^Files: / })).toBeNull()
    expect(screen.getByRole('textbox', { name: 'Your question' })).toBeDisabled()
    expect(screen.getByTestId('drop-zone')).toHaveAttribute('aria-disabled', 'true')
    expect(sessionStorage.getItem('rag-session-token')).toBeNull()
    await user.click(screen.getByRole('button', { name: 'Start again' }))
    expect(screen.queryByText(SESSION_ENDED)).toBeNull()
    expect(screen.getByRole('textbox', { name: 'Your question' })).toHaveValue('')
    expect(screen.getByText('Ask questions about your documents')).toBeInTheDocument()
    await ask()
    await screen.findByText('An answer.')
    expect(withoutMeters(calls)).toEqual(['GET /uploads', 'POST /questions', 'POST /sessions', 'POST /questions'])
  })

})

describe('deleting the session', () => {
  test('Cancel comes before Delete on every screen, and has the focus: Enter deletes nothing', async () => {
    heldSession()
    const { user, calls } = renderApp()
    await user.click(deleteButton())
    const [cancel, remove] = within(screen.getByRole('alertdialog')).getAllByRole('button')
    expect(cancel).toHaveTextContent('Cancel')
    expect(remove).toHaveTextContent('Delete')
    // The order in the page is the order on the screen: no style turns it around at any width.
    const footer = cancel.parentElement!
    expect(footer).toBe(remove.parentElement)
    expect(footer).toHaveClass('flex')
    for (const element of [footer, cancel, remove]) {
      expect(element.className).not.toMatch(/-reverse|flex-col|(^|[\s:-])order-|flex-wrap/)
    }
    expect(cancel).toHaveFocus()
    await user.keyboard('{Enter}')
    expect(screen.queryByRole('alertdialog')).toBeNull()
    expect(calls).not.toContain('DELETE /session')
  })

  test('the dialog says what goes; Cancel sends nothing', async () => {
    heldSession()
    const { user, calls } = renderApp()
    await user.click(deleteButton())
    const dialog = screen.getByRole('alertdialog', { name: 'Delete this session?' })
    expect(dialog).toHaveTextContent(
      'Your uploaded files, their passages and this session will be deleted. This cannot be undone. The sample document stays.',
    )
    await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))
    expect(screen.queryByRole('alertdialog')).toBeNull()
    expect(withoutMeters(calls)).toEqual(['GET /uploads'])
    expect(sessionStorage.getItem('rag-session-token')).toBe('held-token')
  })

  test('Delete says "Deleting…", then the page returns to the first view with a confirmation', async () => {
    heldSession()
    const held = gate()
    const { user, ask } = renderApp({ 'POST /questions': answer, 'DELETE /session': held.answer })
    await ask()
    await screen.findByText('An answer.')
    await user.click(deleteButton())
    await user.click(screen.getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(held.pending).toBe(1))
    const deleting = screen.getByRole('button', { name: 'Deleting…' })
    expect(deleting).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Cancel' })).toBeDisabled()
    held.release({ status: 200, body: { deleted: true } })
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(screen.getByText(DELETED)).toBeInTheDocument()
    expect(screen.queryByText('An answer.')).toBeNull()
    expect(screen.getByText('Ask questions about your documents')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Delete session' })).toBeNull()
    expect(sessionStorage.length).toBe(0)
  })

  test('the confirmation goes after a few seconds', async () => {
    heldSession()
    const { user } = renderApp({ 'DELETE /session': { status: 200, body: { deleted: true } } })
    await user.click(deleteButton())
    await user.click(screen.getByRole('button', { name: 'Delete' }))
    await screen.findByText(DELETED)
    await waitFor(() => expect(screen.queryByText(DELETED)).toBeNull(), { timeout: 6000 })
  }, 10_000)

  test("during an upload: the API's message in the dialog, the upload stopped, then the first view", async () => {
    heldSession()
    const jobs = gate()
    const { user, upload, calls } = renderApp({
      'POST /uploads': queued,
      'GET /jobs/1': jobs.answer,
      'DELETE /session': { status: 202, body: { deleted: false, detail: DELETE_PENDING } },
    })
    await upload(pdf())
    await waitFor(() => expect(jobs.pending).toBe(1))
    await user.click(deleteButton())
    await user.click(screen.getByRole('button', { name: 'Delete' }))
    const dialog = await screen.findByRole('alertdialog', { name: 'Session ended' })
    expect(within(dialog).getByText(DELETE_PENDING)).toBeInTheDocument()
    // It stays until the visitor has read it: Escape does not close it.
    await user.keyboard('{Escape}')
    expect(screen.getByRole('alertdialog', { name: 'Session ended' })).toBeInTheDocument()
    expect(within(dialog).queryByRole('button', { name: 'Cancel' })).toBeNull()
    await user.click(within(dialog).getByRole('button', { name: 'OK' }))
    expect(screen.queryByRole('alertdialog')).toBeNull()
    expect(screen.queryByRole('list', { name: 'Uploads' })).toBeNull()
    expect(screen.queryByText(DELETED)).toBeNull()
    expect(screen.queryByText(SESSION_ENDED)).toBeNull()
    expect(sessionStorage.length).toBe(0)
    // The upload's progress is no longer followed, and no new session is started for it.
    act(() => jobs.release(job({ status: 'running', pages_done: 0, pages_total: 3 })))
    await new Promise((resolve) => setTimeout(resolve, 30))
    expect(calls.filter((call) => call === 'GET /jobs/1')).toHaveLength(1)
    expect(calls).not.toContain('POST /sessions')
  })

  test('a delete that gets no reply: the reason in the dialog, the session kept, and Delete again works', async () => {
    heldSession()
    const { user } = renderApp({
      'DELETE /session': [
        () => Promise.reject(new TypeError('Failed to fetch')),
        { status: 200, body: { deleted: true } },
      ],
    })
    await user.click(deleteButton())
    await user.click(screen.getByRole('button', { name: 'Delete' }))
    const dialog = screen.getByRole('alertdialog')
    expect((await within(dialog).findByRole('alert')).textContent).toBe(UNREACHABLE)
    expect(sessionStorage.getItem('rag-session-token')).toBe('held-token')
    await user.click(within(dialog).getByRole('button', { name: 'Delete' }))
    await screen.findByText(DELETED)
  })

  test('a delete finding the session already ended: the dialog closes and the ended banner shows', async () => {
    heldSession()
    const { user } = renderApp({
      'DELETE /session': refusal(401, 'Your session has ended. Reload the page to start a new one.'),
    })
    await user.click(deleteButton())
    await user.click(screen.getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(screen.getByText(SESSION_ENDED)).toBeInTheDocument()
    expect(sessionStorage.getItem('rag-session-token')).toBeNull()
  })
})
