// The frame: a slim top bar with the session's meters and its delete button, the banners, then
// the documents panel beside the main area on a wide screen, stacked on a phone. Light or dark
// follows the system's setting. Opening the page calls nothing: a session starts only with the
// visitor's first action.
import { useCallback, useEffect, useState, useSyncExternalStore } from 'react'
import {
  FILES_USED,
  MAX_FILES,
  MAX_QUESTIONS,
  QUESTIONS_USED,
  refreshUsage,
  resetSessionState,
  sessionState,
  subscribe,
} from '@/api'
import { Ask } from '@/components/Ask'
import { Documents } from '@/components/Documents'
import { Banners, DELETED, DeleteSession, SessionBar, Toast, minutesLeft, useNow } from '@/components/Session'

function useSystemTheme() {
  useEffect(() => {
    const dark = window.matchMedia?.('(prefers-color-scheme: dark)')
    if (!dark) return
    const apply = () => document.documentElement.classList.toggle('dark', dark.matches)
    apply()
    dark.addEventListener('change', apply)
    return () => dark.removeEventListener('change', apply)
  }, [])
}

export default function App({ pollMs }: { pollMs?: number }) {
  useSystemTheme()
  const state = useSyncExternalStore(subscribe, sessionState)
  const now = useNow()
  // A new value draws the panels afresh: after a delete, or to start again.
  const [view, setView] = useState(0)
  const [toast, setToast] = useState<string | null>(null)
  const clearToast = useCallback(() => setToast(null), [])

  // The API alone says that a session has ended. It is asked for the session's use when the page
  // opens with one, again until it has answered, and once the time is up by this computer's clock.
  const { held, ended } = state
  const expiresAt = state.usage?.expiresAt
  useEffect(() => {
    if (held && (expiresAt === undefined || now >= Date.parse(expiresAt))) void refreshUsage()
  }, [held, expiresAt, now])

  const startAgain = () => {
    resetSessionState()
    setView((value) => value + 1)
  }
  const afterDelete = (pending: boolean) => {
    resetSessionState()
    setView((value) => value + 1)
    if (!pending) setToast(DELETED)
  }

  // Controls are disabled where the API would refuse them anyway, with its reason on hover.
  const stopped = ended ? 'The session has ended.' : state.capReached
  const filesFull = (state.usage?.files ?? 0) >= MAX_FILES
  const questionsFull = (state.usage?.questions ?? 0) >= MAX_QUESTIONS

  return (
    <div className="flex min-h-svh flex-col">
      <header className="border-b">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div className="flex min-w-0 items-baseline gap-3">
            <h1 className="text-base font-semibold tracking-tight">RAG Engine</h1>
            <p className="truncate text-sm text-muted-foreground">
              Answers from your own documents, with their sources
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
            {state.usage !== null && !ended && (
              <SessionBar usage={state.usage} minutes={minutesLeft(state.usage, now)} />
            )}
            <DeleteSession canDelete={held && !ended} onDeleted={afterDelete} />
          </div>
        </div>
      </header>

      <Banners state={state} onStartAgain={startAgain} />

      <div
        key={view}
        className="mx-auto grid w-full max-w-6xl flex-1 grid-cols-1 gap-6 px-4 py-6 wrap-anywhere lg:grid-cols-[minmax(0,1fr)_minmax(0,2fr)]"
      >
        <aside>
          <Documents
            pollMs={pollMs}
            disabled={stopped !== null || filesFull}
            disabledReason={stopped ?? (filesFull ? FILES_USED : undefined)}
          />
        </aside>
        <main className="flex items-start justify-center">
          <Ask
            disabled={stopped !== null || questionsFull}
            disabledReason={stopped ?? (questionsFull ? QUESTIONS_USED : undefined)}
          />
        </main>
      </div>

      <Toast message={toast} onGone={clearToast} />
    </div>
  )
}
