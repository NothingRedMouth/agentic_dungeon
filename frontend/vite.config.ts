import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  base: './',
  server: {
    host: 'localhost',
    port: 5173,
    proxy: {
      // Forward the GM core API so the UI can call relative /api/v1/* without CORS.
      '/api': { target: 'http://localhost:8000', changeOrigin: true },
    },
  },
})
