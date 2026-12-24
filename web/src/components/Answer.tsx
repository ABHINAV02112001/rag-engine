// The latest answer: the answer itself, then each claim beside the passage it cites, located by
// the passage's own pages, section or rows (never a page the model wrote), then every passage
// the answer was given. Everything here came from the model or an uploaded file, so it is all
// plain text: React text children only, nothing made into a link or an image. The model's words are
// in the page's own typeface and a document's in the serif; the accent line marks a cited passage.
import { useId, useState } from 'react'
import { ChevronDown, CircleAlert, Info } from 'lucide-react'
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
    <div className="flex flex-col gap-10">
      {reply.abstained ? (
        // Calm, not an error: saying so is the system working as meant.
        <div role="status" className="flex gap-3 rounded-xl border bg-card p-5 shadow-card sm:p-6">
          <Info aria-hidden className="mt-1 size-4 shrink-0 text-muted-foreground" />
          <div className="flex flex-col gap-1">
            <p className="text-base font-semibold">{ABSTAINED}</p>
            <p className="text-sm whitespace-pre-wrap text-muted-foreground">{reply.answer}</p>
          </div>
        </div>
      ) : (
        <Card className="gap-3">
          <CardHeader>
            <CardTitle role="heading" aria-level={2} className="text-xl font-semibold">
              Answer
            </CardTitle>
          </CardHeader>
          <CardContent>
            <p className="text-lg leading-7 whitespace-pre-wrap">{reply.answer}</p>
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
        <section
          aria-labelledby="sources-heading"
          className="flex flex-col gap-5 rounded-xl border bg-card p-5 shadow-card sm:p-6"
        >
          <h2 id="sources-heading" className="text-xl font-semibold">
            Sources
          </h2>
          <ul className="flex flex-col gap-7">
            {reply.claims.map((claim, index) => {
              const passage = claim.passage === null ? undefined : passages.get(claim.passage)
              return (
                <li
                  key={index}
                  aria-label={`Claim ${index + 1}`}
                  className="grid gap-5 border-t pt-7 first:border-t-0 first:pt-0 md:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]"
                >
                  <p className="text-base font-medium whitespace-pre-wrap">{claim.text}</p>
                  {passage ? (
                    <PassageCard passage={passage} cited />
                  ) : (
                    <div>
                      <Badge variant="outline" className="text-muted-foreground">{NO_PASSAGE}</Badge>
                    </div>
                  )}
                </li>
              )
            })}
          </ul>
        </section>
      )}

      {reply.passages.length > 0 && <AllPassages passages={reply.passages} cited={new Set(reply.claims.map((claim) => claim.passage))} />}
    </div>
  )
}

function AllPassages({ passages, cited }: { passages: Passage[]; cited: Set<number | null> }) {
  const [open, setOpen] = useState(false)
  const id = useId()
  const count = passages.length
  return (
    <section className="flex flex-col gap-3">
      <div>
        <Button
          variant="outline"
          aria-expanded={open}
          aria-controls={id}
          onClick={() => setOpen(!open)}
        >
          {open ? 'Hide' : 'Show'} the {count} {count === 1 ? 'passage' : 'passages'} the answer was given
          <ChevronDown aria-hidden data-icon="inline-end" className={cn('transition-transform', open && 'rotate-180')} />
        </Button>
      </div>
      {open && (
        <ul id={id} aria-label="Every passage the answer was given" className="flex flex-col gap-5 rounded-xl border bg-card p-5 shadow-card sm:p-6">
          {passages.map((passage) => (
            <li key={passage.number}>
              <PassageCard passage={passage} cited={cited.has(passage.number)} />
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}

function PassageCard({ passage, cited }: { passage: Passage; cited: boolean }) {
  return (
    <div
      aria-label={`Passage ${passage.number}`}
      role="group"
      className={cn(
        'flex min-w-0 flex-col gap-2 border-l-2 bg-passage px-4 py-3',
        cited ? 'border-primary' : 'border-border',
      )}
    >
      <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 text-xs leading-[1.125rem]">
        <span className="text-muted-foreground">Passage {passage.number}</span>
        <span className="max-w-full truncate font-medium" title={passage.file_name}>
          {passage.file_name}
        </span>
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
      {/* The space around the text is the card's, not the text's: a folded text with padding of
          its own shows the top of the next line in it. */}
      <p
        id={id}
        className={cn(
          'w-full font-serif text-[0.9375rem] leading-[1.4375rem] whitespace-pre-wrap',
          long && !open && 'line-clamp-6',
        )}
      >
        {text}
      </p>
      {long && (
        <Button
          variant="link"
          size="xs"
          className="px-0 text-muted-foreground underline hover:text-foreground"
          aria-expanded={open} aria-controls={id} onClick={() => setOpen(!open)}>
          {open ? 'Show less' : 'Show all'}
        </Button>
      )}
    </div>
  )
}
