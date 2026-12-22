import { cleanup } from '@testing-library/react'
import { afterEach, expect, vi } from 'vitest'
import '@testing-library/jest-dom/vitest'
import { resetSessionState } from '@/api'
import { takeUnlikeReplies } from './hostile'

// Each test starts with an empty page, the real fetch and no session token.
// A test whose fake API served a reply the real API could not have sent fails.
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  sessionStorage.clear()
  resetSessionState()
  expect(takeUnlikeReplies(), 'fake replies unlike the real API (web/src/test/api-replies.json)').toEqual([])
})
