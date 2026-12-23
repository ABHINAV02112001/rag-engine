import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, test } from 'vitest'
import App from '@/App'
import { resetSessionState } from '@/api'
import {
  HOSTILE,
  HOSTILE_REPLIES,
  NOT_SHOWN,
  REFUSAL_REPLIES,
  expectNothingActive,
  expectShownExactly,
  hostileFile,
  installFakeApi,
  type FakeReply,
  type Field,
} from './hostile'

const ALL_FIELDS = Object.keys(HOSTILE) as Field[]

// Every string the fake API sends, with the key it sits under.
function strings(value: unknown, key = ''): [string, string][] {
  if (typeof value === 'string') return [[key, value]]
  if (Array.isArray(value)) return value.flatMap((item) => strings(item, key))
  if (value && typeof value === 'object') {
    return Object.entries(value).flatMap(([name, item]) => strings(item, name))
  }
  return []
}

// Stands in for a screen until the screens exist: each value as a React text child.
function PlainProbe({ values }: { values: string[] }) {
  return (
    <ul>
      {values.map((value) => (
        <li key={value}>{value}</li>
      ))}
    </ul>
  )
}

describe('the hostile-render harness', () => {
  test('every value carries a bare URL, a Markdown link, an img tag, a script tag and a javascript: link', () => {
    for (const value of Object.values(HOSTILE)) {
      expect(value).toContain('https://evil.example/bare')
      expect(value).toContain('[click here](https://evil.example/markdown)')
      expect(value).toContain('<img src=')
      expect(value).toContain('<script>alert(1)</script>')
      expect(value).toContain('javascript:alert(1)')
    }
  })

  test('every string the fake API sends for showing is hostile, and every field is sent', () => {
    const sent = [...strings(HOSTILE_REPLIES), ...strings(REFUSAL_REPLIES)]
    const shown = sent.filter(([key]) => !NOT_SHOWN.includes(key)).map(([, value]) => value)
    const hostile = new Set(Object.values(HOSTILE))
    expect(shown.filter((value) => !hostile.has(value))).toEqual([])
    const unsent = ALL_FIELDS.filter((field) => field !== 'uploadName')
      .filter((field) => !shown.includes(HOSTILE[field]))
    expect(unsent).toEqual([])
  })

  test('the file being uploaded keeps its hostile name', () => {
    expect(hostileFile().name).toBe(`${HOSTILE.uploadName}.txt`)
  })

  test('the fake API answers each call the app makes with its hostile reply', async () => {
    const calls = installFakeApi()
    const reply = await fetch('/questions', { method: 'POST' })
    expect(reply.status).toBe(200)
    expect((await reply.json()).answer).toBe(HOSTILE.answer)
    const refused = installFakeApi(REFUSAL_REPLIES)
    const refusal = await fetch('/questions', { method: 'POST' })
    expect(refusal.status).toBe(429)
    expect((await refusal.json()).detail).toBe(HOSTILE.questionRefused)
    expect([calls, refused]).toEqual([['POST /questions'], ['POST /questions']])
  })

  test('plain text passes: every value shown exactly, nothing active in the page', () => {
    render(<PlainProbe values={Object.values(HOSTILE)} />)
    expectShownExactly(ALL_FIELDS)
    expectNothingActive()
  })

})

// The screens themselves, against the fake API. The hostile file is dropped on the page, as a
// visitor could, rather than picked through the file dialog.
function dropHostileFile() {
  fireEvent.drop(screen.getByTestId('drop-zone'), { dataTransfer: { files: [hostileFile()] } })
}

function held() {
  let release: () => void = () => {}
  const released = new Promise<void>((resolve) => (release = resolve))
  return { released, release: () => release() }
}

describe('the screens, with hostile text in every field they receive', () => {
  test('the first view, before anything is uploaded: nothing active in the page', () => {
    installFakeApi()
    render(<App pollMs={1} />)
    expectNothingActive()
  })

  test("uploading: the visitor's file name, then the API's name and the job's reason, shown exactly", async () => {
    const upload = held()
    installFakeApi({
      ...HOSTILE_REPLIES,
      'POST /uploads': async () => {
        await upload.released
        return HOSTILE_REPLIES['POST /uploads'] as FakeReply
      },
    })
    render(<App pollMs={1} />)
    dropHostileFile()
    // While it is being sent, the row shows the name from the visitor's own computer.
    await waitFor(() => expectShownExactly(['uploadName']))
    expectNothingActive()
    upload.release()
    // Once the job reports, its name and its reason (the job failed) are the API's.
    await waitFor(() => expectShownExactly(['jobFileName', 'jobError']))
    expectNothingActive()
  })

  test("a page opened again: the names of the files the API lists, shown exactly", async () => {
    installFakeApi()
    sessionStorage.setItem('rag-session-token', 'held')
    render(<App pollMs={1} />)
    await waitFor(() => expectShownExactly(['listedFileName']))
    expectNothingActive()
  })

  test("a refused upload: the API's reason and the file's name, shown exactly", async () => {
    installFakeApi(REFUSAL_REPLIES)
    render(<App pollMs={1} />)
    dropHostileFile()
    await waitFor(() => expectShownExactly(['uploadName', 'uploadRefused']))
    expectNothingActive()
  })

  test("an answer: the answer, each claim and every passage's file name, location and text, shown exactly", async () => {
    installFakeApi()
    const user = userEvent.setup()
    render(<App pollMs={1} />)
    await user.type(screen.getByRole('textbox', { name: 'Your question' }), 'q')
    await user.click(screen.getByRole('button', { name: 'Ask' }))
    await waitFor(() => expectShownExactly(['answer', 'claim1', 'claim2', 'passage1FileName', 'passage1Location', 'passage1Text']))
    expectNothingActive()
    // The passage no claim cites is listed with every passage the answer was given.
    await user.click(screen.getByRole('button', { name: /passages the answer was given/ }))
    expectShownExactly(['passage2FileName', 'passage2Location', 'passage2Text'])
    // Unfolding a passage changes nothing in what is shown.
    for (const button of screen.queryAllByRole('button', { name: 'Show all' })) await user.click(button)
    expectShownExactly(['answer', 'claim1', 'claim2', 'passage1Text', 'passage2Text'])
    expectNothingActive()
  })

  test("a refused question: the API's reason next to Ask, shown exactly", async () => {
    installFakeApi(REFUSAL_REPLIES)
    const user = userEvent.setup()
    render(<App pollMs={1} />)
    await user.type(screen.getByRole('textbox', { name: 'Your question' }), 'q')
    await user.click(screen.getByRole('button', { name: 'Ask' }))
    await waitFor(() => expectShownExactly(['questionRefused']))
    expectNothingActive()
  })

  test("a delete during an upload: the API's message in the dialog, shown exactly", async () => {
    installFakeApi(REFUSAL_REPLIES)
    sessionStorage.setItem('rag-session-token', 'held')
    resetSessionState()
    const user = userEvent.setup()
    render(<App pollMs={1} />)
    await user.click(screen.getByRole('button', { name: 'Delete session' }))
    await user.click(screen.getByRole('button', { name: 'Delete' }))
    await waitFor(() => expectShownExactly(['deletePending']))
    // The dialog is drawn outside the page's container: the whole body is checked.
    expectNothingActive(document.body)
  })

  test('every field the fake API sends is covered by a screen test above', () => {
    const covered: Field[] = [
      'uploadName', 'jobFileName', 'listedFileName', 'jobError', 'uploadRefused', 'answer', 'claim1', 'claim2',
      'passage1FileName', 'passage1Location', 'passage1Text', 'passage2FileName',
      'passage2Location', 'passage2Text', 'questionRefused', 'deletePending',
    ]
    expect([...covered].sort()).toEqual([...ALL_FIELDS].sort())
  })
})
