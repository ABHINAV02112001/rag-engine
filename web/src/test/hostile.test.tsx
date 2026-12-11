import { render } from '@testing-library/react'
import { describe, expect, test } from 'vitest'
import {
  HOSTILE,
  HOSTILE_REPLIES,
  NOT_SHOWN,
  REFUSAL_REPLIES,
  expectNothingActive,
  expectShownExactly,
  hostileFile,
  installFakeApi,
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
    expect(hostileFile().name).toBe(HOSTILE.uploadName)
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

  test.todo('each screen shows every field it receives exactly, with nothing active in the page')
})
