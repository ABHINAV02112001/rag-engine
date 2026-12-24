// Asking and the answer: the question box and its switch, the sample button and the example
// chips, the answer with each claim beside its own passage, "I don't know" shown calmly, and
// each refusal kept next to the Ask button in the API's own words.
import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, test } from 'vitest'
import App from '@/App'
import { SAMPLE_DOCUMENT, UNREACHABLE, UNREADABLE, type AnswerReply } from '@/api'
import { ABSTAINED, CLAIMS_UNREADABLE, NO_PASSAGE } from '@/components/Answer'
import { EXAMPLES } from '@/components/Ask'
import { gate, installFakeApi, sessionReply, type FakeReplies, type FakeReply } from './hostile'

const LONG = Array.from({ length: 12 }, (_, line) => `Line ${line + 1} of a long passage.`).join('\n')

const answer = (change: Partial<AnswerReply> = {}): FakeReply => ({
  status: 200,
  body: {
    answer: 'The framework has four functions.',
    abstained: false,
    claims_unreadable: false,
    claims: [
      { text: 'There are four functions.', passage: 2 },
      { text: 'A claim the model did not tie to a passage.', passage: null },
      { text: 'A claim naming a passage it was not given.', passage: 9 },
    ],
    passages: [
      { number: 1, file_name: 'notes.md', location: 'section Intro', text: 'A short passage.' },
      { number: 2, file_name: 'NIST.AI.100-1.pdf', location: 'page 20', text: LONG },
      { number: 3, file_name: 'plain.txt', location: '', text: 'No location here.' },
    ],
    ...change,
  } satisfies AnswerReply,
})
const refusal = (status: number, detail: string): FakeReply => ({ status, body: { detail } })

type Sent = { source: string; question: string }

function renderApp(replies: FakeReplies) {
  const calls = installFakeApi({ 'POST /sessions': sessionReply(), ...replies })
  const user = userEvent.setup()
  render(<App pollMs={1} />)
  const box = () => screen.getByRole('textbox', { name: 'Your question' })
  const askButton = () => screen.getByRole('button', { name: /^(Ask|Working…)$/ })
  const sent = (): Sent[] =>
    (fetch as unknown as { mock: { calls: [string, RequestInit][] } }).mock.calls
      .filter(([path]) => path === '/questions')
      .map(([, init]) => JSON.parse(init.body as string))
  const type = async (text: string) => {
    await user.clear(box())
    await user.type(box(), text)
  }
  return { calls, user, box, askButton, sent, type }
}

describe('what the design says', () => {
  const OPENING = 'Answers you can check against the source.'

  test('the opening words stay until the first answer: a refused question does not move the page', async () => {
    const { askButton, type } = renderApp({
      'POST /questions': [refusal(429, 'Please wait a few seconds between questions.'), answer()],
    })
    expect(screen.getByRole('heading', { name: OPENING })).toBeInTheDocument()
    await type('q')
    await userEvent.click(askButton())
    await screen.findByText('Please wait a few seconds between questions.')
    expect(screen.getByRole('heading', { name: OPENING })).toBeInTheDocument()
    await userEvent.click(askButton())
    await screen.findByText('The framework has four functions.')
    expect(screen.queryByRole('heading', { name: OPENING })).toBeNull()
  })

  // Only the styles that carry a meaning: the serif for a document's words, the accent for cited.
  test("a document's words are in the serif, the model's are not, and only a cited passage has the accent line", async () => {
    const { user, askButton, type } = renderApp({ 'POST /questions': answer() })
    await type('q')
    await user.click(askButton())
    expect(await screen.findByText('The framework has four functions.')).not.toHaveClass('font-serif')
    const claim = within(screen.getByRole('listitem', { name: 'Claim 1' }))
    expect(claim.getByText('There are four functions.')).not.toHaveClass('font-serif')
    expect(claim.getByText(/Line 1 of a long passage/)).toHaveClass('font-serif')
    expect(claim.getByRole('group', { name: 'Passage 2' })).toHaveClass('border-primary')
    await user.click(screen.getByRole('button', { name: /passages the answer was given/ }))
    const all = within(screen.getByRole('list', { name: 'Every passage the answer was given' }))
    expect(all.getByRole('group', { name: 'Passage 2' })).toHaveClass('border-primary')
    expect(all.getByRole('group', { name: 'Passage 3' })).toHaveClass('border-border')
    expect(all.getByRole('group', { name: 'Passage 3' })).not.toHaveClass('border-primary')
  })
})

describe('the question box', () => {
  test('starts empty, on "My files", with Ask disabled until there is a question', async () => {
    const { box, askButton, type } = renderApp({})
    expect(box()).toHaveValue('')
    expect(screen.getByRole('radio', { name: 'My files' })).toHaveAttribute('aria-checked', 'true')
    expect(screen.getByRole('radio', { name: 'Sample document' })).toHaveAttribute('aria-checked', 'false')
    expect(askButton()).toBeDisabled()
    await type('   ')
    expect(askButton()).toBeDisabled()
    await type('What is it?')
    expect(askButton()).toBeEnabled()
  })

  test('Ask sends the question about my files; while it works the button says so and placeholders show', async () => {
    const held = gate()
    const { user, askButton, sent, type, box } = renderApp({ 'POST /questions': held.answer })
    await type('What are the functions?')
    await user.click(askButton())
    await waitFor(() => expect(held.pending).toBe(1))
    expect(askButton()).toHaveTextContent('Working…')
    expect(askButton()).toBeDisabled()
    expect(screen.getByRole('status', { name: 'The answer is on its way' })).toBeInTheDocument()
    expect(screen.getByRole('radio', { name: 'Sample document' })).toBeDisabled()
    held.release(answer())
    expect(await screen.findByText('The framework has four functions.')).toBeInTheDocument()
    expect(sent()).toEqual([{ question: 'What are the functions?', source: 'own' }])
    expect(askButton()).toHaveTextContent('Ask')
    // The question stays in the box and is not repeated under the answer.
    expect(box()).toHaveValue('What are the functions?')
    expect(screen.getAllByText('What are the functions?', { exact: false })).toHaveLength(1)
  })

  test('Ctrl+Enter asks; Enter alone does not', async () => {
    const { user, box, sent, type } = renderApp({ 'POST /questions': answer() })
    await type('First line')
    await user.keyboard('{Enter}')
    expect(sent()).toEqual([])
    expect(box()).toHaveValue('First line\n')
    await user.keyboard('{Control>}{Enter}{/Control}')
    await screen.findByText('The framework has four functions.')
    expect(sent()).toEqual([{ question: 'First line\n', source: 'own' }])
  })

  test('while the sample is picked the box says which document answers, and only then', async () => {
    const { user } = renderApp({})
    const named = `Answers come from the sample document, ${SAMPLE_DOCUMENT}.`
    expect(screen.queryByText(named)).toBeNull()
    await user.click(screen.getByRole('radio', { name: 'Sample document' }))
    expect(within(screen.getByRole('region', { name: 'Ask a question' })).getByText(named)).toBeInTheDocument()
    await user.click(screen.getByRole('radio', { name: 'My files' }))
    expect(screen.queryByText(named)).toBeNull()
  })

  test('the switch sends the question to the sample document', async () => {
    const { user, askButton, sent, type } = renderApp({ 'POST /questions': answer() })
    await user.click(screen.getByRole('radio', { name: 'Sample document' }))
    await type('What is it?')
    await user.click(askButton())
    await screen.findByText('The framework has four functions.')
    expect(sent()).toEqual([{ question: 'What is it?', source: 'sample' }])
  })

  test('the sample button asks the first example when the box is empty, and fills the box with it', async () => {
    const { user, box, sent } = renderApp({ 'POST /questions': answer() })
    await user.click(screen.getByRole('button', { name: 'Try the sample document' }))
    await screen.findByText('The framework has four functions.')
    expect(sent()).toEqual([{ question: EXAMPLES[0], source: 'sample' }])
    expect(box()).toHaveValue(EXAMPLES[0])
    expect(screen.getByRole('radio', { name: 'Sample document' })).toHaveAttribute('aria-checked', 'true')
  })

  test('the sample button asks the typed question, if there is one', async () => {
    const { user, sent, type } = renderApp({ 'POST /questions': answer() })
    await type('My own question')
    await user.click(screen.getByRole('button', { name: 'Try the sample document' }))
    await screen.findByText('The framework has four functions.')
    expect(sent()).toEqual([{ question: 'My own question', source: 'sample' }])
  })

  test('an example chip fills the box and picks the sample, and sends nothing', async () => {
    const { user, box, calls } = renderApp({ 'POST /questions': answer() })
    const chips = within(screen.getByRole('list', { name: 'Example questions' })).getAllByRole('button')
    expect(chips.map((chip) => chip.textContent)).toEqual(EXAMPLES)
    await user.click(chips[1])
    expect(box()).toHaveValue(EXAMPLES[1])
    expect(screen.getByRole('radio', { name: 'Sample document' })).toHaveAttribute('aria-checked', 'true')
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(calls).toEqual([])
  })
})

describe('the answer', () => {
  async function asked(reply: FakeReply) {
    const app = renderApp({ 'POST /questions': reply })
    await app.type('q')
    await app.user.click(app.askButton())
    await waitFor(() => expect(app.askButton()).toHaveTextContent('Ask'))
    return app
  }

  test('each claim sits beside its own passage: file name, its own location, its text', async () => {
    await asked(answer())
    expect(screen.getByRole('heading', { name: 'Answer' })).toBeInTheDocument()
    const claim = within(screen.getByRole('listitem', { name: 'Claim 1' }))
    expect(claim.getByText('There are four functions.')).toBeInTheDocument()
    const passage = within(claim.getByRole('group', { name: 'Passage 2' }))
    expect(passage.getByText('NIST.AI.100-1.pdf')).toBeInTheDocument()
    expect(passage.getByText('page 20')).toBeInTheDocument()
    expect(passage.getByText(/Line 12 of a long passage\./).textContent).toBe(LONG)
  })

  test('a claim with no passage, or naming one it was not given, is tagged "No passage cited"', async () => {
    await asked(answer())
    for (const name of ['Claim 2', 'Claim 3']) {
      const claim = within(screen.getByRole('listitem', { name }))
      expect(claim.getByText(NO_PASSAGE)).toBeInTheDocument()
      expect(claim.queryByRole('group')).toBeNull()
    }
  })

  test('a long passage is folded to six lines with "Show all"; a short one is not folded', async () => {
    const { user } = await asked(answer())
    const claim = within(screen.getByRole('listitem', { name: 'Claim 1' }))
    const text = claim.getByText(/Line 1 of a long passage/)
    const toggle = claim.getByRole('button', { name: 'Show all' })
    expect(text).toHaveClass('line-clamp-6')
    // Padding on the folded text itself would show the top of a seventh line. This pins the
    // cause; only a real browser shows the line.
    expect(text.className).not.toMatch(/(^|\s)p[xytb]?-/)
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    await user.click(toggle)
    expect(text).not.toHaveClass('line-clamp-6')
    expect(claim.getByRole('button', { name: 'Show less' })).toHaveAttribute('aria-expanded', 'true')
    await user.click(screen.getByRole('button', { name: /passages the answer was given/ }))
    const short = within(screen.getByRole('list', { name: 'Every passage the answer was given' }))
    expect(within(short.getByRole('group', { name: 'Passage 1' })).queryByRole('button')).toBeNull()
  })

  test('every passage the answer was given is listed on request, with its location only when it has one', async () => {
    const { user } = await asked(answer())
    expect(screen.queryByRole('list', { name: 'Every passage the answer was given' })).toBeNull()
    await user.click(screen.getByRole('button', { name: 'Show the 3 passages the answer was given' }))
    const list = within(screen.getByRole('list', { name: 'Every passage the answer was given' }))
    expect(list.getAllByRole('group').map((group) => group.getAttribute('aria-label'))).toEqual([
      'Passage 1',
      'Passage 2',
      'Passage 3',
    ])
    expect(within(list.getByRole('group', { name: 'Passage 1' })).getByText('section Intro')).toBeInTheDocument()
    const third = list.getByRole('group', { name: 'Passage 3' })
    expect(third.textContent).toBe('Passage 3plain.txtNo location here.')
  })

  test('"I don\'t know" is shown calmly: a neutral note, not an error and not an answer card', async () => {
    await asked(answer({ answer: "I don't know.", abstained: true, claims: [] }))
    const note = screen.getByText(ABSTAINED).closest('[role="status"]') as HTMLElement
    expect(note).not.toBeNull()
    expect(within(note).getByText("I don't know.")).toBeInTheDocument()
    expect(note.className).not.toContain('destructive')
    expect(screen.queryByRole('alert')).toBeNull()
    expect(screen.queryByRole('heading', { name: 'Answer' })).toBeNull()
    expect(screen.queryByRole('heading', { name: 'Sources' })).toBeNull()
  })

  test('claims that could not be read get the amber note, and the answer is still shown', async () => {
    await asked(answer({ claims_unreadable: true, claims: [] }))
    expect(screen.getByRole('note')).toHaveTextContent(CLAIMS_UNREADABLE)
    expect(screen.getByText('The framework has four functions.')).toBeInTheDocument()
  })

  test('only the latest answer is shown', async () => {
    const app = renderApp({
      'POST /questions': [answer(), answer({ answer: 'A second answer.', claims: [] })],
    })
    await app.type('first')
    await app.user.click(app.askButton())
    await screen.findByText('The framework has four functions.')
    await app.type('second')
    await app.user.click(app.askButton())
    await screen.findByText('A second answer.')
    expect(screen.queryByText('The framework has four functions.')).toBeNull()
  })
})

describe('refusals of a question', () => {
  // The API's own words, as src/api/app.py and src/api/sessions.py write them.
  const REFUSALS: [string, FakeReply][] = [
    ['a question too long', refusal(400, 'The question is too long. The limit is 1000 characters.')],
    ['no files stored yet', refusal(409, 'There are no files in this session yet. Upload one and wait for it to finish.')],
    ['the sample not available', refusal(409, 'The sample document is not available right now.')],
    ['the questions quota', refusal(429, 'This session has used its 30 questions.')],
    ['asking too fast', refusal(429, 'Please wait a few seconds between questions.')],
    ['the model failing', refusal(502, 'The answer could not be produced this time. Nothing was retried. You can ask again; it counts as a new question.')],
    ['a server error', refusal(500, 'Something went wrong on the server. Please try again later.')],
    ['an error page that is not the API\'s', { status: 502, body: '<html>Bad gateway</html>', notTheApi: true }],
  ]

  test.each(REFUSALS)("%s: shown next to Ask in the API's words, until the next question", async (_, reply) => {
    const { user, askButton, type } = renderApp({ 'POST /questions': [reply, answer()] })
    const reason = typeof reply.body === 'string' ? UNREADABLE : (reply.body as { detail: string }).detail
    await type('q')
    await user.click(askButton())
    const alert = await within(screen.getByRole('region', { name: 'Ask a question' })).findByRole('alert')
    expect(alert.textContent).toBe(reason)
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(screen.getByRole('alert').textContent).toBe(reason)
    await user.click(askButton())
    await screen.findByText('The framework has four functions.')
    expect(within(screen.getByRole('region', { name: 'Ask a question' })).queryByRole('alert')).toBeNull()
  })

  test('an unreachable server: the plain sentence next to Ask', async () => {
    const { user, askButton, type } = renderApp({
      'POST /questions': () => Promise.reject(new TypeError('Failed to fetch')),
    })
    await type('q')
    await user.click(askButton())
    const region = within(screen.getByRole('region', { name: 'Ask a question' }))
    expect((await region.findByRole('alert')).textContent).toBe(UNREACHABLE)
  })
})
