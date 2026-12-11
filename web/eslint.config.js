import js from '@eslint/js'
import reactHooks from 'eslint-plugin-react-hooks'
import { defineConfig, globalIgnores } from 'eslint/config'
import globals from 'globals'
import tseslint from 'typescript-eslint'

// The display guards. Everything the app shows comes from uploaded files, the model or the
// visitor, so it is plain text only: nothing in our own code may turn text into HTML, a link,
// an image or anything else the browser would fetch, open or run.

// Elements that link, fetch, embed or run. Lowercase JSX names are real HTML or SVG elements.
const BANNED_ELEMENTS = [
  'a', 'img', 'iframe', 'object', 'embed', 'video', 'audio', 'source', 'link', 'area',
  'script', 'style', 'base', 'form', 'frame', 'image', 'use', 'track',
]
// Attributes that point the browser somewhere, in either spelling React passes through.
const BANNED_ATTRIBUTES = ['href', 'src', 'srcset', 'srcdoc', 'formaction', 'xlinkhref']
// Ways to write HTML or build elements around React.
const BANNED_MEMBERS = [
  'innerHTML', 'outerHTML', 'insertAdjacentHTML', 'createContextualFragment',
  'setHTMLUnsafe', 'parseHTMLUnsafe', 'createElement', 'createElementNS',
  'setAttribute', 'setAttributeNS',
]
const any = (names) => `/^(${names.join('|')})$/`
const anyIgnoringCase = (names) => `/^(${names.join('|')})$/i`

const displayGuards = {
  'no-restricted-syntax': [
    'error',
    {
      selector: "JSXAttribute[name.name='dangerouslySetInnerHTML']",
      message: 'react/no-danger: dangerouslySetInnerHTML is banned; show text as plain text.',
    },
    {
      selector: `JSXOpeningElement[name.name=${any(BANNED_ELEMENTS)}]`,
      message: 'This element links, fetches, embeds or runs something, and is banned.',
    },
    {
      selector: `JSXAttribute[name.name=${anyIgnoringCase(BANNED_ATTRIBUTES)}]`,
      message: 'This attribute points the browser somewhere, and is banned.',
    },
    {
      selector: "JSXAttribute > JSXNamespacedName[name.name='href']",
      message: 'This attribute points the browser somewhere, and is banned.',
    },
    {
      selector: `MemberExpression[property.name=${any(BANNED_MEMBERS)}]`,
      message: 'Writing HTML or building elements outside React is banned.',
    },
    {
      selector: `MemberExpression[property.value=${any(BANNED_MEMBERS)}]`,
      message: 'Writing HTML or building elements outside React is banned.',
    },
    {
      selector: "MemberExpression[object.name='document'][property.name=/^(write|writeln)$/]",
      message: 'document.write is banned.',
    },
    {
      selector: "MemberExpression[object.name='window'][property.name='open']",
      message: 'window.open is banned.',
    },
  ],
  'no-restricted-globals': [
    'error',
    { name: 'open', message: 'window.open is banned.' },
    { name: 'DOMParser', message: 'Parsing HTML is banned.' },
  ],
  'no-restricted-imports': [
    'error',
    {
      patterns: [
        {
          regex: 'markdown|^marked$|^remark|^rehype|^micromark|^mdast|^showdown|^@?mdx|linkify|^autolinker|^anchorme|html-react-parser|^dompurify$|^sanitize-html$',
          message: 'Markdown, link-finding and HTML packages are banned: show text as plain text.',
        },
      ],
    },
  ],
}

export default defineConfig([
  globalIgnores(['dist']),
  {
    // A comment in the code cannot switch a rule off.
    linterOptions: { noInlineConfig: true, reportUnusedDisableDirectives: 'error' },
  },
  {
    // Our own code, the copied-in components and the tests alike.
    files: ['**/*.{ts,tsx}'],
    extends: [js.configs.recommended, tseslint.configs.recommended, reactHooks.configs.flat.recommended],
    languageOptions: { ecmaVersion: 2023, globals: globals.browser },
    rules: displayGuards,
  },
])
