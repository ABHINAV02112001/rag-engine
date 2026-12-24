// The session's parts of the page: the meters and the delete button in the top bar, the delete
// confirmation, the banners for states that affect the whole page, and a short confirmation in
// a corner. Every message from the API is shown in its own words, as plain text.
import { useEffect, useState } from 'react'
import { CircleAlert, Trash2, WifiOff } from 'lucide-react'
import {
  ApiError,
  MAX_FILES,
  MAX_QUESTIONS,
  UNREACHABLE,
  UNREADABLE,
  deleteSession,
  type SessionState,
  type Usage,
} from '@/api'
import { Alert, AlertAction, AlertDescription, AlertTitle } from '@/components/ui/alert'
import {
  AlertDialog,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from '@/components/ui/alert-dialog'
import { Button } from '@/components/ui/button'
import { Progress } from '@/components/ui/progress'

export const SESSION_ENDED = 'This session has ended, and its files are being deleted.'
export const DELETED = 'Session deleted'

/** The time now, again every 30 seconds, for the time left. */
export function useNow(every = 30_000): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), every)
    return () => clearInterval(timer)
  }, [every])
  return now
}

export function minutesLeft(usage: Usage, now: number): number {
  return Math.max(0, Math.floor((Date.parse(usage.expiresAt) - now) / 60_000))
}

function timeLeft(minutes: number): string {
  if (minutes >= 120) return `${Math.floor(minutes / 60)} h left`
  if (minutes >= 1) return `${minutes} min left`
  return 'Less than a minute left'
}

function Meter({ label, used, limit }: { label: string; used: number; limit: number }) {
  const shown = Math.min(used, limit)
  return (
    <div className="flex min-w-24 flex-col gap-1 max-sm:min-w-0 max-sm:flex-1" aria-label={`${label}: ${shown} of ${limit}`} role="group">
      <span className="text-xs whitespace-nowrap text-muted-foreground tabular-nums">
        {label} {shown} of {limit}
      </span>
      <Progress
        value={(100 * shown) / limit}
        aria-label={label}
        className="*:data-[slot=progress-indicator]:bg-foreground/60"
      />
    </div>
  )
}

/** The meters and the time left, shown once a session exists. */
export function SessionBar({ usage, minutes }: { usage: Usage; minutes: number }) {
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2 max-sm:order-last max-sm:w-full">
      <Meter label="Files" used={usage.files} limit={MAX_FILES} />
      <Meter label="Questions" used={usage.questions} limit={MAX_QUESTIONS} />
      <span className="text-xs whitespace-nowrap text-muted-foreground tabular-nums">{timeLeft(minutes)}</span>
    </div>
  )
}

type Phase =
  | { step: 'confirm' }
  | { step: 'deleting' }
  | { step: 'pending'; message: string } // ended now; the files go once the upload finishes
  | { step: 'failed'; message: string }

type DeleteProps = { canDelete: boolean; onDeleted: (pending: boolean) => void }

/** The delete button and its dialog. The dialog stays on the page after the session is gone,
 * so the API's message about a delete during an upload can still be read. */
export function DeleteSession({ canDelete, onDeleted }: DeleteProps) {
  const [open, setOpen] = useState(false)
  const [phase, setPhase] = useState<Phase>({ step: 'confirm' })

  const remove = async () => {
    setPhase({ step: 'deleting' })
    try {
      const reply = await deleteSession()
      if (reply === null || reply.deleted) {
        setOpen(false)
        onDeleted(false)
      } else {
        setPhase({ step: 'pending', message: reply.detail })
      }
    } catch (error) {
      if (error instanceof ApiError && error.sessionEnded) {
        // Already ended: the banner says so.
        setOpen(false)
        return
      }
      setPhase({ step: 'failed', message: error instanceof ApiError ? error.message : UNREADABLE })
    }
  }

  const pending = phase.step === 'pending'
  return (
    <AlertDialog
      open={open}
      onOpenChange={(next) => {
        // While deleting, and once the session has ended, the dialog closes only by its button.
        if (phase.step === 'deleting' || pending) return
        setOpen(next)
        if (next) setPhase({ step: 'confirm' })
      }}
    >
      {canDelete && (
        <Button variant="outline" size="sm" onClick={() => setOpen(true)}>
          <Trash2 aria-hidden data-icon="inline-start" />
          Delete session
        </Button>
      )}
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle className="text-xl font-semibold">{pending ? 'Session ended' : 'Delete this session?'}</AlertDialogTitle>
          <AlertDialogDescription>
            {pending
              ? phase.message
              : 'Your uploaded files, their passages and this session will be deleted. This cannot be undone. The sample document stays.'}
          </AlertDialogDescription>
        </AlertDialogHeader>
        {phase.step === 'failed' && (
          <p role="alert" className="flex items-start gap-1.5 text-sm text-destructive">
            <CircleAlert aria-hidden className="mt-0.5 size-4 shrink-0" />
            <span>{phase.message}</span>
          </p>
        )}
        <AlertDialogFooter>
          {pending ? (
            <Button
              onClick={() => {
                setOpen(false)
                onDeleted(true)
              }}
            >
              OK
            </Button>
          ) : (
            <>
              {/* Cancel comes first and has the focus when the dialog opens, on every screen. */}
              <AlertDialogCancel className="max-sm:flex-1" disabled={phase.step === 'deleting'}>
                Cancel
              </AlertDialogCancel>
              <Button
                variant="destructive"
                className="bg-red-600 text-white hover:bg-red-700 dark:bg-red-600 dark:hover:bg-red-700"
                disabled={phase.step === 'deleting'}
                onClick={() => void remove()}
              >
                {phase.step === 'deleting' ? 'Deleting…' : 'Delete'}
              </Button>
            </>
          )}
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}

type BannerProps = { state: SessionState; onStartAgain: () => void }

/** The states that affect the whole page, across its top. */
export function Banners({ state, onStartAgain }: BannerProps) {
  return (
    <div className="mx-auto flex w-full max-w-6xl flex-col gap-2 px-4 empty:hidden [&:not(:empty)]:pt-4">
      {state.unreachable && (
        <Alert>
          <WifiOff aria-hidden />
          <AlertTitle>{UNREACHABLE}</AlertTitle>
        </Alert>
      )}
      {state.capReached !== null && (
        <Alert variant="destructive">
          <CircleAlert aria-hidden />
          <AlertTitle>{state.capReached}</AlertTitle>
        </Alert>
      )}
      {state.ended && (
        <Alert>
          <CircleAlert aria-hidden />
          <AlertTitle>{SESSION_ENDED}</AlertTitle>
          <AlertDescription>Start again to upload or ask in a new session.</AlertDescription>
          <AlertAction>
            <Button size="sm" onClick={onStartAgain}>
              Start again
            </Button>
          </AlertAction>
        </Alert>
      )}
    </div>
  )
}

/** A short confirmation in a corner, gone after a few seconds. */
export function Toast({ message, onGone }: { message: string | null; onGone: () => void }) {
  useEffect(() => {
    if (message === null) return
    const timer = setTimeout(onGone, 4000)
    return () => clearTimeout(timer)
  }, [message, onGone])
  return (
    <div role="status" aria-live="polite" className="pointer-events-none fixed right-4 bottom-4 z-50">
      {message !== null && (
        <p className="rounded-lg border bg-popover px-3 py-2 text-sm text-popover-foreground shadow-float">
          {message}
        </p>
      )}
    </div>
  )
}
