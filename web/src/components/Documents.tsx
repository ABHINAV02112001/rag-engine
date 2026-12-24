// The left panel: the drop zone and one row per file. Files are sent one after another, because
// the API runs one upload job at a time in a session; each row follows its job's progress in
// pages. Every limit and refusal is the API's: this panel holds no rules of its own, and shows
// the API's reason in its own words, kept until the visitor dismisses it. A page opened again
// asks the API which files the session holds; the browser keeps no list of its own. File names, from the
// visitor's computer or from the API, are shown as plain text only.
import { useCallback, useEffect, useRef, useState, type DragEvent } from 'react'
import { Check, CircleAlert, File as AnyFile, FileCode, FileSpreadsheet, FileText, Upload, X } from 'lucide-react'
import { cn } from 'cn'
import {
  ACCEPTED_EXTENSIONS,
  ApiError,
  FILES_DELETED,
  MAX_FILES,
  MAX_PDF_PAGES,
  MAX_UPLOAD_MB,
  UNREADABLE,
  getJob,
  listFiles,
  refusedBeforeSending,
  uploadFile,
  type JobReply,
} from '@/api'
import { Button } from '@/components/ui/button'
import { Progress } from '@/components/ui/progress'

// The type and size are checked before sending, so an obvious refusal comes at once; the API
// checks them again, and every other limit, itself (src/api/jobs.py, sessions.py).
const ACCEPT = ACCEPTED_EXTENSIONS.join(',')
const TYPES = ['PDF', 'Word', 'TXT', 'Markdown', 'HTML', 'CSV']
const LIMITS = `Up to ${MAX_UPLOAD_MB} MB and ${MAX_PDF_PAGES} pages a file, ${MAX_FILES} files a session.`
// How long a job is followed through a lost connection before its row says so.
const MAX_MISSED_CHECKS = 30

export const NOT_LISTED = 'The files already uploaded could not be listed. Reload the page to try again.'

type Phase = 'waiting' | 'sending' | 'reading' | 'done' | 'refused'

type Row = {
  id: number
  name: string // the visitor's own file name, then the API's once the job reports it
  phase: Phase
  pagesDone: number
  pagesTotal: number | null
  reason: string | null
}

const ICONS: Record<string, typeof AnyFile> = {
  pdf: FileText,
  docx: FileText,
  txt: FileText,
  md: FileText,
  markdown: FileText,
  html: FileCode,
  htm: FileCode,
  csv: FileSpreadsheet,
}

function FileIcon({ name }: { name: string }) {
  const extension = name.includes('.') ? name.split('.').pop()!.toLowerCase() : ''
  const Icon = ICONS[extension] ?? AnyFile
  return <Icon aria-hidden className="size-4 shrink-0 text-muted-foreground" />
}

const pages = (count: number) => `${count} ${count === 1 ? 'page' : 'pages'}`
// A listed file is stored, or its job is still queued or running.
const listedRow = (id: number, job: JobReply): Row => ({
  id,
  name: job.file_name,
  phase: job.status === 'done' ? 'done' : 'reading',
  pagesDone: job.pages_done,
  pagesTotal: job.pages_total,
  reason: null,
})
const reasonOf = (error: unknown) => (error instanceof ApiError ? error.message : UNREADABLE)
const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

type Props = {
  pollMs?: number
  disabled?: boolean
  disabledReason?: string
  onFiles?: (count: number) => void
}

export function Documents({ pollMs = 1000, disabled = false, disabledReason, onFiles }: Props) {
  const [rows, setRows] = useState<Row[]>([])
  const queue = useRef<{ id: number; file: File }[]>([])
  const running = useRef(false)
  const alive = useRef(true)
  const nextId = useRef(1)
  const picker = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const [notListed, setNotListed] = useState(false)
  const [listed, setListed] = useState(false)

  // The files the session holds: those the API has taken, less any it could not process.
  const held = rows.filter((row) => row.phase === 'reading' || row.phase === 'done').length
  useEffect(() => {
    if (listed) onFiles?.(held)
  }, [held, listed, onFiles])

  const update = useCallback((id: number, change: Partial<Row>) => {
    setRows((current) => current.map((row) => (row.id === id ? { ...row, ...change } : row)))
  }, [])

  const refuse = useCallback(
    (id: number, reason: string) => update(id, { phase: 'refused', reason }),
    [update],
  )

  // Follows a file's job until it is done or failed.
  const follow = useCallback(
    async (id: number, jobId: number) => {
      let missed = 0
      while (alive.current) {
        try {
          const job = await getJob(jobId)
          missed = 0
          update(id, { name: job.file_name, pagesDone: job.pages_done, pagesTotal: job.pages_total })
          if (job.status === 'done') return update(id, { phase: 'done' })
          if (job.status === 'failed') return refuse(id, job.error ?? UNREADABLE)
        } catch (error) {
          // A lost connection is waited out for a while; any refusal ends the row at once.
          if (!(error instanceof ApiError && error.status === 0) || ++missed > MAX_MISSED_CHECKS) {
            refuse(id, reasonOf(error))
            return error
          }
        }
        await sleep(pollMs)
      }
    },
    [pollMs, refuse, update],
  )

  // One file: send it, then follow its job.
  const process = useCallback(
    async (id: number, file: File) => {
      update(id, { phase: 'sending' })
      let jobId: number
      try {
        jobId = (await uploadFile(file)).job_id
      } catch (error) {
        refuse(id, reasonOf(error))
        return error
      }
      update(id, { phase: 'reading' })
      return follow(id, jobId)
    },
    [follow, refuse, update],
  )

  // Once the session is gone, and its files with it, the files still waiting are not sent into a
  // new session behind the visitor's back.
  const stopIfEnded = useCallback(
    (failure: unknown) => {
      if (!(failure instanceof ApiError && failure.sessionEnded)) return
      for (const waiting of queue.current.splice(0)) refuse(waiting.id, failure.message)
    },
    [refuse],
  )

  // Works through the queue, one file at a time, until it is empty.
  const pump = useCallback(async () => {
    if (running.current) return
    running.current = true
    try {
      while (alive.current && queue.current.length > 0) {
        const { id, file } = queue.current.shift()!
        stopIfEnded(await process(id, file))
      }
    } finally {
      running.current = false
    }
  }, [process, stopIfEnded])

  // On opening: the files the session already holds, and any still being processed followed to
  // its end. New files wait in the queue meanwhile, as the API takes one upload at a time.
  useEffect(() => {
    let current = true
    alive.current = true
    running.current = true
    const load = async () => {
      try {
        const listed = (await listFiles()).map((job) => ({ row: listedRow(nextId.current++, job), job }))
        if (!current) return
        setRows((rows) => [...listed.map(({ row }) => row), ...rows])
        setListed(true)
        for (const { row, job } of listed) {
          if (row.phase === 'reading') stopIfEnded(await follow(row.id, job.job_id))
        }
      } catch (error) {
        // A session that has ended has its own banner.
        if (!current) return
        setListed(true)
        stopIfEnded(error)
        if (!(error instanceof ApiError && error.sessionEnded)) setNotListed(true)
      }
      if (!current) return
      running.current = false
      void pump()
    }
    void load()
    return () => {
      current = false
      alive.current = false
    }
  }, [follow, pump, stopIfEnded])

  const add = useCallback(
    (files: Iterable<File>) => {
      const added: Row[] = []
      for (const file of files) {
        const id = nextId.current++
        // A file the API would refuse for its type or size is refused here, and never sent.
        const reason = refusedBeforeSending(file)
        if (reason === null) queue.current.push({ id, file })
        const phase: Phase = reason === null ? 'waiting' : 'refused'
        added.push({ id, name: file.name, phase, pagesDone: 0, pagesTotal: null, reason })
      }
      if (added.length === 0) return
      setRows((current) => [...current, ...added])
      void pump()
    },
    [pump],
  )

  const dismiss = (id: number) => setRows((current) => current.filter((row) => row.id !== id))

  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    setDragging(false)
    if (!disabled) add(event.dataTransfer.files)
  }

  return (
    <section aria-labelledby="documents-heading" className="flex flex-col gap-3">
      <h2 id="documents-heading" className="text-xl font-semibold">
        Your documents
      </h2>

      <div
        data-testid="drop-zone"
        aria-disabled={disabled}
        title={disabled ? disabledReason : undefined}
        onDragOver={(event) => {
          event.preventDefault()
          if (!disabled) setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={cn(
          'flex flex-col items-start gap-3 rounded-xl border bg-card p-5 shadow-card transition-colors sm:p-6',
          dragging ? 'border-dashed border-primary bg-secondary' : 'border-border',
          disabled && 'opacity-50',
        )}
      >
        <Upload aria-hidden className="size-6 text-muted-foreground" />
        <p className="text-sm">
          Drop a file here or{' '}
          <Button variant="outline" size="sm" disabled={disabled} onClick={() => picker.current?.click()}>
            choose one
          </Button>
        </p>
        <input
          ref={picker}
          type="file"
          multiple
          accept={ACCEPT}
          aria-label="Choose files to upload"
          className="sr-only"
          tabIndex={-1}
          disabled={disabled}
          onChange={(event) => {
            add(Array.from(event.target.files ?? []))
            event.target.value = ''
          }}
        />
        <ul aria-label="Accepted file types" className="flex flex-wrap gap-x-1.5 text-sm text-muted-foreground">
          {TYPES.map((type) => (
            <li key={type} className="not-first:before:mr-1.5 not-first:before:content-['·']">
              {type}
            </li>
          ))}
        </ul>
        <p className="text-xs text-muted-foreground">{LIMITS}</p>
        <p className="text-xs text-muted-foreground">{FILES_DELETED}</p>
        {disabled && disabledReason && <p className="text-xs text-muted-foreground">{disabledReason}</p>}
      </div>

      {notListed && (
        <p role="alert" className="flex items-start gap-1.5 text-xs text-destructive">
          <CircleAlert aria-hidden className="mt-px size-3.5 shrink-0" />
          <span>{NOT_LISTED}</span>
        </p>
      )}

      {rows.length > 0 && (
        <ul aria-label="Uploads" className="flex flex-col gap-1.5">
          {rows.map((row) => (
            <FileRow key={row.id} row={row} onDismiss={() => dismiss(row.id)} />
          ))}
        </ul>
      )}
    </section>
  )
}

function FileRow({ row, onDismiss }: { row: Row; onDismiss: () => void }) {
  const refused = row.phase === 'refused'
  return (
    <li
      aria-label={row.name}
      data-phase={row.phase}
      className={cn(
        'flex flex-col gap-2 rounded-lg border bg-card px-3 py-2',
        refused ? 'border-destructive/60' : 'border-border',
      )}
    >
      <div className="flex items-center gap-2">
        <FileIcon name={row.name} />
        <p className="min-w-0 flex-1 truncate text-sm" title={row.name}>
          {row.name}
        </p>
        {row.phase === 'done' && (
          <span className="flex shrink-0 items-center gap-1 text-xs text-muted-foreground tabular-nums">
            <Check aria-hidden className="size-3.5" />
            {pages(row.pagesTotal ?? row.pagesDone)}
          </span>
        )}
        {refused && (
          <Button variant="ghost" size="icon-xs" aria-label="Dismiss" onClick={onDismiss}>
            <X aria-hidden />
          </Button>
        )}
      </div>
      <Status row={row} />
    </li>
  )
}

function Status({ row }: { row: Row }) {
  switch (row.phase) {
    case 'waiting':
      return <p className="text-xs text-muted-foreground">Waiting</p>
    case 'sending':
      return (
        <>
          <Progress value={null} aria-label="Upload progress" />
          <p className="text-xs text-muted-foreground">Uploading</p>
        </>
      )
    case 'reading': {
      const total = row.pagesTotal
      const percent = total ? Math.round((100 * row.pagesDone) / total) : null
      return (
        <>
          <Progress value={percent} aria-label="Upload progress" />
          <p className="text-xs text-muted-foreground">
            {total ? `${row.pagesDone} of ${pages(total)}` : 'Reading the file'}
          </p>
        </>
      )
    }
    case 'done':
      return null
    case 'refused':
      return (
        <p role="alert" className="flex items-start gap-1.5 text-xs text-destructive">
          <CircleAlert aria-hidden className="mt-px size-3.5 shrink-0" />
          <span>{row.reason}</span>
        </p>
      )
  }
}
