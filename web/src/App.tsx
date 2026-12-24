// The frame: a slim top bar with the session's meters and its delete button, the banners, the
// opening words until the first answer, then the documents panel beside the main area on a wide screen, stacked on a phone. Light or dark
// follows the system's setting. Opening the page calls nothing: a session starts only with the
// visitor's first action.
import { useCallback, useEffect, useLayoutEffect, useState, useSyncExternalStore } from 'react'
import { cn } from 'cn'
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
  // Before the first drawing, so a dark system never sees a light page.
  useLayoutEffect(() => {
    const dark = window.matchMedia?.('(prefers-color-scheme: dark)')
    if (!dark) return
    const apply = () => document.documentElement.classList.toggle('dark', dark.matches)
    apply()
    dark.addEventListener('change', apply)
    return () => dark.removeEventListener('change', apply)
  }, [])
}

/** The mark, a cited line in brackets, and the name. public/favicon.svg draws the same mark. */
function Wordmark() {
  return (
    <h1 className="flex shrink-0 items-center gap-2.5 text-lg leading-6 tracking-[-0.01em]">
      <svg aria-hidden viewBox="0 0 32 32" className="size-7">
        <rect width="32" height="32" rx="8" fill="#0B6B63" />
        <path d="M12.5 8H8v16h4.5M19.5 8H24v16h-4.5M12.5 16h7" fill="none" stroke="#fff" strokeWidth="2.75" />
      </svg>
      <span className="font-medium">
        <span className="font-bold">RAG</span> Engine
      </span>
    </h1>
  )
}

/** What the product does, across the page until the first answer takes its place. */
function Opening() {
  return (
    <div className="mx-auto w-full max-w-6xl px-4 pt-8 pb-6 lg:pt-14 lg:pb-10">
      <div className="flex max-w-[40rem] flex-col gap-3">
        <p className="text-sm font-medium text-muted-foreground">Ask questions about your documents</p>
        <h2 className="text-3xl leading-[2.125rem] font-[650] tracking-[-0.02em] text-balance lg:text-[2.5rem] lg:leading-11">
          Answers you can check against the source.
        </h2>
        <p className="text-base leading-6 text-muted-foreground">
          Upload a report, a policy or a contract and ask it a question. The points in the answer
          sit beside the passages they cite. When your documents don’t hold the answer, RAG{'\u00a0'}Engine
          is built to say so rather than guess.
        </p>
      </div>
    </div>
  )
}

export default function App({ pollMs }: { pollMs?: number }) {
  useSystemTheme()
  const state = useSyncExternalStore(subscribe, sessionState)
  const now = useNow()
  // A new value draws the panels afresh: after a delete, or to start again.
  const [view, setView] = useState(0)
  const [toast, setToast] = useState<string | null>(null)
  const [answered, setAnswered] = useState(false)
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
    setAnswered(false)
    setView((value) => value + 1)
  }
  const afterDelete = (pending: boolean) => {
    resetSessionState()
    setAnswered(false)
    setView((value) => value + 1)
    if (!pending) setToast(DELETED)
  }

  // Controls are disabled where the API would refuse them anyway, with its reason on hover.
  const stopped = ended ? 'The session has ended.' : state.capReached
  const filesFull = (state.usage?.files ?? 0) >= MAX_FILES
  const questionsFull = (state.usage?.questions ?? 0) >= MAX_QUESTIONS

  return (
    <div className="flex min-h-svh flex-col">
      <header className="border-b bg-card">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3">
          <Wordmark />
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
            {state.usage !== null && !ended && (
              <SessionBar usage={state.usage} minutes={minutesLeft(state.usage, now)} />
            )}
            <DeleteSession canDelete={held && !ended} onDeleted={afterDelete} />
          </div>
        </div>
      </header>

      <Banners state={state} onStartAgain={startAgain} />

      {!answered && <Opening />}

      <div
        key={view}
        className={cn(
          'mx-auto grid w-full max-w-6xl flex-1 grid-cols-1 gap-8 px-4 pb-16 wrap-anywhere lg:grid-cols-[minmax(0,1fr)_minmax(0,2fr)] lg:gap-10',
          answered && 'pt-8',
        )}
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
            onAnswered={() => setAnswered(true)}
            disabled={stopped !== null || questionsFull}
            disabledReason={stopped ?? (questionsFull ? QUESTIONS_USED : undefined)}
          />
        </main>
      </div>

      <Toast message={toast} onGone={clearToast} />
    </div>
  )
}
