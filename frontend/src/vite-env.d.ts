/// <reference types="vite/client" />

declare global {
  interface Window {
    desktop?: {
      version: () => Promise<string>
      minimize: () => void
      maximize: () => void
      close: () => void
    }
  }
}

export {}
