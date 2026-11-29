import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  base: './',
  server: {
    host: 'localhost',
    port: 5173,
    proxy: {
      // Forward the player backend (backend.app) so the UI calls relative
      // /api/v1/* without CORS.
      '/api': { target: 'http://localhost:8001', changeOrigin: true },
    },
  },
})
