// The frame: a slim top bar, then the documents panel beside the main area on a wide screen,
// stacked on a phone. Light or dark follows the system's setting. Opening the page calls
// nothing: a session starts only with the visitor's first action.
import { useEffect } from 'react'
import { Documents } from '@/components/Documents'
import { Card, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'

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
  return (
    <div className="flex min-h-svh flex-col">
      <header className="border-b">
        <div className="mx-auto flex max-w-6xl items-baseline gap-3 px-4 py-3">
          <h1 className="text-base font-semibold tracking-tight">RAG Engine</h1>
          <p className="truncate text-sm text-muted-foreground">
            Answers from your own documents, with their sources
          </p>
        </div>
      </header>

      <div className="mx-auto grid w-full max-w-6xl flex-1 gap-6 px-4 py-6 lg:grid-cols-[1fr_2fr]">
        <aside>
          <Documents pollMs={pollMs} />
        </aside>
        <main className="flex items-start justify-center lg:pt-10">
          <Card className="w-full max-w-lg">
            <CardHeader>
              <CardTitle>Ask questions about your documents</CardTitle>
              <CardDescription>
                Upload a file and ask about it. Each answer cites the passages it comes from, and
                when the documents do not hold the answer, it says so instead of guessing.
              </CardDescription>
            </CardHeader>
          </Card>
        </main>
      </div>
    </div>
  )
}
