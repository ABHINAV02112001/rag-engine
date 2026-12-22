// The session's parts of the page: the meters, a limit reached disabling its control with the
// reason on hover, the banners (server unreachable, spending limit, session ended or expired),
// and the delete flow, a delete during an upload included.
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, test } from 'vitest'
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
import { DELETED, SESSION_ENDED } from '@/components/Session'
import { gate, installFakeApi, sessionReply, type FakeReplies, type FakeReply } from './hostile'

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

/** A session this tab already holds, as after a reload: its token and what it has used. */
function heldSession(usage: { files?: number; questions?: number; expiresInMinutes?: number } = {}) {
  sessionStorage.setItem('rag-session-token', 'held-token')
  sessionStorage.setItem(
    'rag-session-usage',
    JSON.stringify({
      expiresAt: new Date(Date.now() + (usage.expiresInMinutes ?? 600) * 60_000).toISOString(),
      files: usage.files ?? 0,
      questions: usage.questions ?? 0,
    }),
  )
  resetSessionState()
}

function renderApp(replies: FakeReplies = {}) {
  const calls = installFakeApi({ 'POST /sessions': sessionReply(), ...replies })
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
const deleteButton = () => screen.getByRole('button', { name: 'Delete session' })

describe('the meters', () => {
  test('none before a session; after the first upload: files, questions and the time left', async () => {
    const { upload } = renderApp({ 'POST /uploads': queued, 'GET /jobs/1': job() })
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

  test('a question counts once answered, and once the model has failed, but not when refused', async () => {
    heldSession()
    const { ask } = renderApp({
      'POST /questions': [
        answer,
        refusal(502, 'The answer could not be produced this time.'),
        refusal(429, 'Please wait a few seconds between questions.'),
      ],
    })
    await ask()
    expect(meter('Questions')).toHaveAccessibleName('Questions: 1 of 30')
    await ask()
    expect(meter('Questions')).toHaveAccessibleName('Questions: 2 of 30')
    await ask()
    expect(meter('Questions')).toHaveAccessibleName('Questions: 2 of 30')
  })

  test('a file counts once its job is created, even if the job fails; a refused upload does not', async () => {
    heldSession()
    const { upload } = renderApp({
      'POST /uploads': [queued, refusal(429, 'Another file is still being processed. Please wait for it.')],
      'GET /jobs/1': job({ status: 'failed', error: 'The file could not be processed.' }),
    })
    await upload(pdf('a.pdf'), pdf('b.pdf'))
    await waitFor(() => expect(screen.getByRole('listitem', { name: 'b.pdf' })).toHaveAttribute('data-phase', 'refused'))
    expect(meter('Files')).toHaveAccessibleName('Files: 1 of 5')
  })

  test('what is counted is kept in the tab, so a reload shows the same meters', async () => {
    const { upload, ask } = renderApp({ 'POST /uploads': queued, 'GET /jobs/1': job(), 'POST /questions': answer })
    await upload(pdf())
    await waitFor(() => expect(meter('Files')).toHaveAccessibleName('Files: 1 of 5'))
    await ask()
    expect(meter('Questions')).toHaveAccessibleName('Questions: 1 of 30')
    // A reload: the page is drawn again from what the tab kept, and the client reads it again.
    cleanup()
    resetSessionState()
    render(<App pollMs={1} />)
    expect(meter('Files')).toHaveAccessibleName('Files: 1 of 5')
    expect(meter('Questions')).toHaveAccessibleName('Questions: 1 of 30')
  })

  test('the meters survive a reload of the tab', () => {
    heldSession({ files: 3, questions: 7, expiresInMinutes: 45.5 })
    renderApp()
    expect(meter('Files')).toHaveAccessibleName('Files: 3 of 5')
    expect(meter('Questions')).toHaveAccessibleName('Questions: 7 of 30')
    expect(screen.getByText('45 min left')).toBeInTheDocument()
  })
})

describe('limits reached', () => {
  test('five files: the meter is full and the drop zone is disabled, with the reason', async () => {
    heldSession({ files: 5 })
    const { calls } = renderApp()
    expect(within(meter('Files')).getByRole('progressbar')).toHaveAttribute('aria-valuenow', '100')
    const zone = screen.getByTestId('drop-zone')
    expect(zone).toHaveAttribute('aria-disabled', 'true')
    expect(zone).toHaveAttribute('title', FILES_USED)
    expect(within(zone).getByText(FILES_USED)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'choose one' })).toBeDisabled()
    fireEvent.drop(zone, { dataTransfer: { files: [pdf()] } })
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(calls).toEqual([])
    expect(screen.queryByRole('list', { name: 'Uploads' })).toBeNull()
  })

  test('thirty questions: the meter is full and asking is disabled, with the reason', () => {
    heldSession({ questions: 30 })
    renderApp()
    expect(within(meter('Questions')).getByRole('progressbar')).toHaveAttribute('aria-valuenow', '100')
    expect(screen.getByRole('region', { name: 'Ask a question' })).toHaveAttribute('title', QUESTIONS_USED)
    expect(screen.getByRole('textbox', { name: 'Your question' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Try the sample document' })).toBeDisabled()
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
    expect(calls).toEqual(['POST /questions', 'POST /sessions', 'POST /questions'])
  })

  test('a session past its time: the ended banner, with nothing sent', async () => {
    heldSession({ expiresInMinutes: -1 })
    const { calls } = renderApp()
    expect(screen.getByText(SESSION_ENDED)).toBeInTheDocument()
    expect(screen.getByRole('textbox', { name: 'Your question' })).toBeDisabled()
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(calls).toEqual([])
  })
})

describe('deleting the session', () => {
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
    expect(calls).toEqual([])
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
