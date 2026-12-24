// The main area: the question box with its "My files | Sample document" switch, and below it the
// latest answer, placeholder blocks while one is on its way, or (before any, while the session
// has no file) a card with the sample document's button and example questions. A chip only fills the box;
// nothing is sent until the visitor asks. A refusal stays next to the Ask button, in the API's
// own words, until the next question.
import { useState, type KeyboardEvent } from 'react'
import { CircleAlert } from 'lucide-react'
import { ApiError, SAMPLE_DOCUMENT, UNREADABLE, askQuestion, type AnswerReply, type Source } from '@/api'
import { Answer } from '@/components/Answer'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { Textarea } from '@/components/ui/textarea'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'

// Questions about the sample document, SAMPLE_DOCUMENT.
export const EXAMPLES = [
  'What are the four functions of the AI RMF Core?',
  'What makes an AI system trustworthy, according to the framework?',
  'Who is the framework meant for?',
]

type Props = {
  disabled?: boolean
  disabledReason?: string
  showSample?: boolean
  onWriting?: () => void
}

export function Ask({ disabled = false, disabledReason, showSample = true, onWriting }: Props) {
  const [question, setText] = useState('')
  const [source, setSource] = useState<Source>('own')
  const [working, setWorking] = useState(false)
  const [answer, setAnswer] = useState<AnswerReply | null>(null)
  const [refusal, setRefusal] = useState<string | null>(null)

  const setQuestion = (text: string) => {
    setText(text)
    if (text.trim() !== '') onWriting?.()
  }

  const ask = async (text: string, from: Source) => {
    if (working || disabled || text.trim() === '') return
    setWorking(true)
    setRefusal(null)
    try {
      setAnswer(await askQuestion(text, from))
    } catch (error) {
      setRefusal(error instanceof ApiError ? error.message : UNREADABLE)
    } finally {
      setWorking(false)
    }
  }

  const trySample = () => {
    const text = question.trim() === '' ? EXAMPLES[0] : question
    setQuestion(text)
    setSource('sample')
    void ask(text, 'sample')
  }

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
      event.preventDefault()
      void ask(question, source)
    }
  }

  const blocked = working || disabled
  return (
    <div className="flex w-full max-w-3xl min-w-0 flex-col gap-10">
      <section aria-label="Ask a question" className="flex flex-col gap-3" title={disabled ? disabledReason : undefined}>
        <Textarea
          aria-label="Your question"
          placeholder="Ask a question about your documents"
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={onKeyDown}
          disabled={disabled}
          className="min-h-24 resize-none bg-card px-4 py-3 leading-6 shadow-card md:text-base dark:bg-card"
        />
        <div className="flex flex-wrap items-center justify-between gap-3">
          <ToggleGroup
            type="single"
            variant="outline"
            aria-label="Answer from"
            value={source}
            disabled={blocked}
            onValueChange={(value) => {
              if (value === 'own' || value === 'sample') setSource(value)
            }}
          >
            <ToggleGroupItem value="own" className="not-data-[state=on]:bg-card">My files</ToggleGroupItem>
            <ToggleGroupItem value="sample" className="not-data-[state=on]:bg-card">Sample document</ToggleGroupItem>
          </ToggleGroup>
          <Button size="lg" className="px-5" onClick={() => void ask(question, source)} disabled={blocked || question.trim() === ''}>
            {working ? 'Working…' : 'Ask'}
          </Button>
        </div>
        {source === 'sample' && (
          <p className="text-xs text-muted-foreground">Answers come from the sample document, {SAMPLE_DOCUMENT}.</p>
        )}
        {refusal !== null && (
          <p role="alert" className="flex items-start gap-1.5 text-sm text-destructive">
            <CircleAlert aria-hidden className="mt-0.5 size-4 shrink-0" />
            <span>{refusal}</span>
          </p>
        )}
      </section>

      {working ? (
        <div aria-label="The answer is on its way" role="status" className="flex flex-col gap-3">
          <Skeleton className="h-24 w-full" />
          <Skeleton className="h-16 w-full" />
          <Skeleton className="h-16 w-full" />
        </div>
      ) : answer !== null ? (
        <Answer reply={answer} />
      ) : showSample ? (
        <Card>
          <CardHeader>
            <CardTitle role="heading" aria-level={2} className="text-xl font-semibold text-balance">
              No file to hand? Start with a real one.
            </CardTitle>
            <CardDescription>The sample document is {SAMPLE_DOCUMENT}.</CardDescription>
          </CardHeader>
          <CardContent
            className="flex flex-col items-start gap-6"
            title={disabled ? disabledReason : undefined}
          >
            <Button variant="secondary" size="lg" className="px-4" onClick={trySample} disabled={blocked}>
              Try the sample document
            </Button>
            <div className="flex flex-col gap-2">
              <p className="text-xs text-muted-foreground">Or start from a question about the sample:</p>
              <ul aria-label="Example questions" className="flex flex-wrap gap-2">
                {EXAMPLES.map((example) => (
                  <li key={example}>
                    <Button
                      variant="outline"
                      size="xs"
                      className="h-auto min-h-8 max-w-full px-3 py-1 text-left text-sm whitespace-normal dark:border-border dark:bg-background dark:hover:bg-muted"
                      disabled={blocked}
                      onClick={() => {
                        setQuestion(example)
                        setSource('sample')
                      }}
                    >
                      {example}
                    </Button>
                  </li>
                ))}
              </ul>
            </div>
          </CardContent>
        </Card>
      ) : null}
    </div>
  )
}
