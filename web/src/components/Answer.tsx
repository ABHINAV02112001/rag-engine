// The latest answer: the answer itself, then each claim beside the passage it cites, located by
// the passage's own pages, section or rows (never a page the model wrote), then every passage
// the answer was given. Everything here came from the model or an uploaded file, so it is all
// plain text: React text children only, nothing made into a link or an image.
import { useId, useState } from 'react'
import { CircleAlert, Info } from 'lucide-react'
import { cn } from 'cn'
import type { AnswerReply, Passage } from '@/api'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'

export const ABSTAINED = "The documents don't contain the answer"
export const CLAIMS_UNREADABLE =
  "The answer's claims could not be read, so no claim is linked to a passage."
export const NO_PASSAGE = 'No passage cited'
// A passage longer than this is folded to about six lines, with a button to show it all.
const FOLD_CHARACTERS = 500
const FOLD_LINES = 6

export function Answer({ reply }: { reply: AnswerReply }) {
  const passages = new Map(reply.passages.map((passage) => [passage.number, passage]))
  return (
    <div className="flex flex-col gap-6">
      {reply.abstained ? (
        // Calm, not an error: saying so is the system working as meant.
        <div role="status" className="flex gap-3 rounded-xl border bg-muted/40 px-4 py-3">
          <Info aria-hidden className="mt-0.5 size-4 shrink-0 text-muted-foreground" />
          <div className="flex flex-col gap-1">
            <p className="text-sm font-medium">{ABSTAINED}</p>
            <p className="text-sm whitespace-pre-wrap text-muted-foreground">{reply.answer}</p>
          </div>
        </div>
      ) : (
        <Card>
          <CardHeader>
            <CardTitle role="heading" aria-level={2}>
              Answer
            </CardTitle>
          </CardHeader>
          <CardContent>
            <p className="text-sm leading-relaxed whitespace-pre-wrap">{reply.answer}</p>
          </CardContent>
        </Card>
      )}

      {reply.claims_unreadable && (
        <p
          role="note"
          className="flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-sm text-amber-900 dark:text-amber-200"
        >
          <CircleAlert aria-hidden className="mt-0.5 size-4 shrink-0" />
          <span>{CLAIMS_UNREADABLE}</span>
        </p>
      )}

      {reply.claims.length > 0 && (
        <section aria-labelledby="sources-heading" className="flex flex-col gap-3">
          <h2 id="sources-heading" className="text-sm font-semibold">
            Sources
          </h2>
          <ul className="flex flex-col gap-3">
            {reply.claims.map((claim, index) => {
              const passage = claim.passage === null ? undefined : passages.get(claim.passage)
              return (
                <li
                  key={index}
                  aria-label={`Claim ${index + 1}`}
                  className="grid gap-3 rounded-xl border p-3 md:grid-cols-2"
                >
                  <p className="text-sm whitespace-pre-wrap">{claim.text}</p>
                  {passage ? (
                    <PassageCard passage={passage} />
                  ) : (
                    <div>
                      <Badge variant="secondary">{NO_PASSAGE}</Badge>
                    </div>
                  )}
                </li>
              )
            })}
          </ul>
        </section>
      )}

      {reply.passages.length > 0 && <AllPassages passages={reply.passages} />}
    </div>
  )
}

function AllPassages({ passages }: { passages: Passage[] }) {
  const [open, setOpen] = useState(false)
  const id = useId()
  const count = passages.length
  return (
    <section className="flex flex-col gap-3">
      <div>
        <Button variant="ghost" size="sm" aria-expanded={open} aria-controls={id} onClick={() => setOpen(!open)}>
          {open ? 'Hide' : 'Show'} the {count} {count === 1 ? 'passage' : 'passages'} the answer was given
        </Button>
      </div>
      {open && (
        <ul id={id} aria-label="Every passage the answer was given" className="flex flex-col gap-2">
          {passages.map((passage) => (
            <li key={passage.number}>
              <PassageCard passage={passage} />
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}

function PassageCard({ passage }: { passage: Passage }) {
  return (
    <div
      aria-label={`Passage ${passage.number}`}
      role="group"
      className="flex min-w-0 flex-col gap-2 rounded-lg bg-muted/40 p-3"
    >
      <div className="flex min-w-0 flex-wrap items-center gap-2 text-xs">
        <span className="text-muted-foreground">Passage {passage.number}</span>
        <Badge variant="outline" className="max-w-full">
          <span className="truncate" title={passage.file_name}>
            {passage.file_name}
          </span>
        </Badge>
        {passage.location !== '' && <span className="text-muted-foreground">{passage.location}</span>}
      </div>
      <Folded text={passage.text} />
    </div>
  )
}

function Folded({ text }: { text: string }) {
  const long = text.length > FOLD_CHARACTERS || text.split('\n').length > FOLD_LINES
  const [open, setOpen] = useState(false)
  const id = useId()
  return (
    <div className="flex flex-col items-start gap-1">
      {/* The whole text is always in the page; folding only hides the rest from view. */}
      {/* The space around the text is the box's, not the text's: a folded text with padding of
          its own shows the top of the next line in it. */}
      <div className="w-full rounded-md bg-background px-2.5 py-2">
        <p
          id={id}
          className={cn(
            'text-xs leading-relaxed whitespace-pre-wrap text-muted-foreground',
            long && !open && 'line-clamp-6',
          )}
        >
          {text}
        </p>
      </div>
      {long && (
        <Button variant="link" size="xs" aria-expanded={open} aria-controls={id} onClick={() => setOpen(!open)}>
          {open ? 'Show less' : 'Show all'}
        </Button>
      )}
    </div>
  )
}
