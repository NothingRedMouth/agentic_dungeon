/// <reference types="vite/client" />

declare global {
  interface ImportMetaEnv {
    /** "true" → talk to the live core API (proxied to :8000); otherwise the offline mock. */
    readonly VITE_USE_API?: string
  }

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
