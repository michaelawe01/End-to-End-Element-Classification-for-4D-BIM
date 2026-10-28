import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// Port 5180 - distinct from buvisdata's frontend (5175) and backend (8001),
// and from Elclassify's own API server (8010), so all four can run at once.
export default defineConfig({
  plugins: [react()],
  server: { port: 5180 },
  preview: { port: 5180 },
})
