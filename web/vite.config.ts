/// <reference types="vitest/config" />
import path from 'node:path'
import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The API's paths, forwarded by the dev server so the page and the API share one address
// while developing, as they do when the API serves the built files.
const API = 'http://127.0.0.1:8000'
const API_PATHS = ['/sessions', '/session', '/uploads', '/jobs', '/questions']

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: { alias: { '@': path.resolve(import.meta.dirname, './src') } },
  server: { proxy: Object.fromEntries(API_PATHS.map((p) => [p, API])) },
  test: { environment: 'jsdom', setupFiles: ['./src/test/setup.ts'] },
})
