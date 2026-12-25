// The dependency allowlist. Any package added to package.json fails this test until it is
// reviewed and added here; anything shipped in the page must be in RUNTIME.
import { expect, test } from 'vitest'
import inter from '../../node_modules/@fontsource-variable/inter/LICENSE?raw'
import serif from '../../node_modules/@fontsource-variable/source-serif-4/LICENSE?raw'
import manifest from '../../package.json'
import carried from '../../public/font-licenses.txt?raw'

const RUNTIME = [
  '@fontsource-variable/inter',
  // The serif for text quoted from a document, so it never looks like the model's own words. From
  // Inter's publisher and repository, with signed provenance, the SIL Open Font License, no
  // install script and no dependencies; its files are built into the page, never fetched.
  '@fontsource-variable/source-serif-4',
  'class-variance-authority',
  'cn',
  'lucide-react',
  'radix-ui',
  'react',
  'react-dom',
  'tw-animate-css',
]

const DEVELOPMENT = [
  '@eslint/js',
  '@tailwindcss/vite',
  '@testing-library/jest-dom',
  '@testing-library/react',
  '@testing-library/user-event',
  '@types/node',
  '@types/react',
  '@types/react-dom',
  '@vitejs/plugin-react',
  'eslint',
  'eslint-plugin-react-hooks',
  'globals',
  'jsdom',
  'tailwindcss',
  'typescript',
  'typescript-eslint',
  'vite',
  'vitest',
]

const sections = manifest as Record<string, unknown>
const names = (section: string) => Object.keys((sections[section] ?? {}) as object)

test('only allowed packages ship in the page', () => {
  expect(names('dependencies').filter((name) => !RUNTIME.includes(name))).toEqual([])
})

test('only allowed packages are used to build and test', () => {
  expect(names('devDependencies').filter((name) => !DEVELOPMENT.includes(name))).toEqual([])
})

test('no package comes in any other way', () => {
  const other = ['peerDependencies', 'optionalDependencies', 'bundleDependencies', 'overrides']
  expect(other.filter((section) => section in sections)).toEqual([])
})

test('every version is pinned exactly', () => {
  const versions = Object.values({
    ...(sections.dependencies as object),
    ...(sections.devDependencies as object),
  }) as string[]
  expect(versions.filter((version) => !/^\d+\.\d+\.\d+$/.test(version))).toEqual([])
})

test('the page carries the notices and the license of every font built into it', () => {
  const fonts = names('dependencies').filter((name) => name.startsWith('@fontsource'))
  expect(fonts).toEqual(['@fontsource-variable/inter', '@fontsource-variable/source-serif-4'])
  for (const license of [inter, serif]) {
    const terms = license.slice(license.indexOf('SIL OPEN FONT LICENSE Version 1.1'))
    expect(terms.length).toBeGreaterThan(3000)
    expect(carried).toContain(terms.trim())
  }
  expect(carried).toContain('Copyright 2016 The Inter Project Authors')
  // The package names only "Google Inc."; this is the notice inside the font files themselves.
  expect(carried).toContain('2014 - 2021 Adobe Systems Incorporated')
  expect(carried).toContain('Reserved Font Name')
})
