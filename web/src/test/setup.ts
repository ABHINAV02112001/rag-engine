import { cleanup } from '@testing-library/react'
import { afterEach, vi } from 'vitest'
import '@testing-library/jest-dom/vitest'
import { resetSessionState } from '@/api'

// Each test starts with an empty page, the real fetch and no session token.
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  sessionStorage.clear()
  resetSessionState()
})
