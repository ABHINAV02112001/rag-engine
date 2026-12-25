// @vitest-environment node
//
// The built page contains other people's code, whose licenses ask that their notices go with it.
// public/package-licenses.txt carries them. This builds the page in memory, looks at which
// packages really ended up in it, and fails if one is missing from the file or its text differs.
import { build } from 'vite'
import { expect, test } from 'vitest'
import carried from '../../public/package-licenses.txt?raw'

const licenses = import.meta.glob<string>(
  [
    '../../node_modules/*/{LICENSE,LICENSE.md,LICENSE.txt,license}',
    '../../node_modules/@*/*/{LICENSE,LICENSE.md,LICENSE.txt,license}',
  ],
  { query: '?raw', import: 'default' },
)

// These have no license file in node_modules: one is published without it, the other is copied
// into src/. Their notices are the ones in their own repositories.
const NOTICES: Record<string, string> = {
  'react-remove-scroll-bar': 'Copyright (c) 2025 Anton Korzunov <thekashey@gmail.com>',
  'shadcn/ui': 'Copyright (c) 2023 shadcn',
}

const tidy = (text: string) => text.replace(/\r/g, '').replace(/[ \t]+$/gm, '').trim()
const terms = (text: string) => text.slice(text.indexOf('Permission is hereby granted'))

const sections = new Map<string, string>()
for (const section of tidy(carried).split(/^={79}$/m).slice(1)) {
  const [names, ...text] = section.trim().split('\n\n')
  for (const name of names.split(/\s+/)) sections.set(name, text.join('\n\n'))
}

async function licenseOf(name: string): Promise<string> {
  const path = Object.keys(licenses).find((p) =>
    p.toLowerCase().startsWith(`../../node_modules/${name}/license`),
  )
  if (!path) throw new Error(`${name} has no license file`)
  // Vite's own file goes on to list the packages inside Vite, which are not in the page.
  return tidy((await licenses[path]()).split('# Licenses of bundled dependencies')[0])
}

/** The package a file belongs to, or undefined for a file of our own. */
function packageOf(file: string): string | undefined {
  const parts = file.replaceAll('\\', '/').split('node_modules/')
  const inside = parts.at(-1)!.split('/')
  return parts.length > 1 ? inside.slice(0, inside[0].startsWith('@') ? 2 : 1).join('/') : undefined
}

async function packagesInThePage(): Promise<string[]> {
  const names = new Set<string>(['shadcn/ui'])
  const styles = new Set<string>()
  const result = await build({
    logLevel: 'silent',
    build: { write: false },
    plugins: [
      {
        name: 'note-the-style-packages',
        enforce: 'pre',
        // Read as the file is loaded: later steps replace its imports by their content.
        async load(id) {
          if (!id.endsWith('/src/index.css')) return
          const code = await this.fs.readFile(id, { encoding: 'utf8' })
          for (const [, name] of code.matchAll(/^@import "([^."][^"]*)"/gm)) styles.add(name)
        },
      },
    ],
  })
  for (const output of [result].flat()) {
    if (!('output' in output)) throw new Error('the build gave no output')
    for (const chunk of output.output) {
      if (chunk.type !== 'chunk') continue
      for (const [id, module] of Object.entries(chunk.modules)) {
        if (module.renderedLength === 0) continue
        const name = packageOf(id)
        if (name) names.add(name)
        else if (id.startsWith('\0')) names.add(id.slice(1).split('/')[0]) // the build tool's helper
        else expect(id.replaceAll('\\', '/')).toContain('/src/') // anything else is of unknown origin
      }
    }
  }
  for (const style of styles) {
    if (!style.startsWith('@fontsource')) names.add(style) // the fonts have a file of their own
  }
  return [...names].sort()
}

test('the page carries the notice of every package built into it, and of no other', async () => {
  const inside = await packagesInThePage()
  expect(inside.length).toBeGreaterThan(30)
  expect([...sections.keys()].sort()).toEqual(inside)
}, 60_000)

test('every notice is word for word the one its package comes with', async () => {
  for (const [name, text] of sections) {
    if (name in NOTICES) {
      expect(text, name).toContain(NOTICES[name])
      expect(terms(text), name).toBe(terms(await licenseOf('react')))
    } else {
      expect(text, name).toBe(await licenseOf(name))
    }
  }
})
