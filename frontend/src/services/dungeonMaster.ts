import type { Message } from '../domain'

export interface DungeonMasterService {
  reply(history: Message[], signal?: AbortSignal): AsyncGenerator<string>
  rollD20(signal?: AbortSignal): Promise<number>
  /**
   * Drop any live backend session so the next turn starts a clean one — the
   * "new game" boundary (the player's "Очистить текущую историю" button).
   */
  reset(): void
}

const replies = [
  'Пламя факела дрожит, когда вы переступаете порог. За аркой тянется узкий коридор, а на камнях видны свежие следы — кто-то прошёл здесь совсем недавно.\n\nИз темноты доносится тихий звон металла. Что будете делать?',
  'Старый механизм отвечает глухим щелчком. Каменная плита медленно отъезжает в сторону, открывая лестницу вниз. Оттуда тянет холодом и пахнет мокрой землёй.\n\nНа стене вы замечаете выцарапанный знак: три полумесяца вокруг звезды.',
  'Незнакомец поднимает взгляд от карты и на секунду замирает. «Если вы ищете проход к нижним залам, вам понадобится ключ хранителя. Последний раз его видели у переправы». Он указывает на дорогу, уходящую на север.',
]

export class MockDungeonMasterService implements DungeonMasterService {
  async rollD20(signal?: AbortSignal): Promise<number> {
    await new Promise<void>((resolve, reject) => {
      const timeout = window.setTimeout(resolve, 90)
      signal?.addEventListener('abort', () => {
        window.clearTimeout(timeout)
        reject(new DOMException('Roll cancelled', 'AbortError'))
      }, { once: true })
    })
    return Math.floor(Math.random() * 20) + 1
  }

  async *reply(history: Message[], signal?: AbortSignal) {
    const message = replies[history.filter((item) => item.role === 'user').length % replies.length]
    const words = message.split(/(\s+)/)
    for (const word of words) {
      if (signal?.aborted) return
      await new Promise((resolve) => window.setTimeout(resolve, 28))
      yield word
    }
  }

  reset(): void {
    // The mock keeps no server-side state; nothing to drop.
  }
}

/** localStorage key for the live backend session id. */
const SESSION_STORAGE_KEY = 'dungeon-gm-session-id'

/**
 * Live AI-GM backend: talks to the player backend (`backend.app`) over the
 * Vite-proxied `/api/v1/*` routes.
 *
 * The backend is **session-based** — it owns the conversation history and the
 * scene state (HP/AC/conditions) in SQLite, so each player turn is a single
 * `{ prompt }` to the session's `/actions` endpoint and we never ship history.
 * The first turn lazily creates a session; its id is persisted to localStorage
 * so a page reload resumes the same campaign. `reset()` drops it so the next
 * turn opens a clean session ("new game").
 */
export class HttpDungeonMasterService implements DungeonMasterService {
  private sessionId: string | null =
    typeof window !== 'undefined' ? window.localStorage.getItem(SESSION_STORAGE_KEY) : null

  reset(): void {
    this.sessionId = null
    if (typeof window !== 'undefined') window.localStorage.removeItem(SESSION_STORAGE_KEY)
  }

  private async ensureSession(signal?: AbortSignal): Promise<string> {
    if (this.sessionId) return this.sessionId
    const response = await fetch('/api/v1/sessions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt_profile: 'default' }),
      signal,
    })
    if (!response.ok) {
      const detail = (await response.text().catch(() => '')).slice(0, 300)
      throw new Error(`GM session ${response.status}${detail ? ` — ${detail}` : ''}`)
    }
    const data = (await response.json()) as { session_id: string }
    this.sessionId = data.session_id
    if (typeof window !== 'undefined') window.localStorage.setItem(SESSION_STORAGE_KEY, data.session_id)
    return data.session_id
  }

  async *reply(history: Message[], signal?: AbortSignal): AsyncGenerator<string> {
    const last = history[history.length - 1]
    const prompt = last ? last.content : ''
    const sessionId = await this.ensureSession(signal)

    const response = await fetch(`/api/v1/sessions/${sessionId}/actions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt }),
      signal,
    })
    if (!response.ok) {
      const detail = (await response.text().catch(() => '')).slice(0, 300)
      throw new Error(`GM API ${response.status}${detail ? ` — ${detail}` : ''}`)
    }
    const data = (await response.json()) as { narrative?: string }
    const narrative = data.narrative ?? ''
    if (!narrative.trim()) return

    const lines = narrative.split('\n')
    for (let i = 0; i < lines.length; i++) {
      if (signal?.aborted) return
      yield lines[i] + (i < lines.length - 1 ? '\n' : '')
      if (i < lines.length - 1) await new Promise((resolve) => setTimeout(resolve, 28))
    }
  }

  async rollD20(): Promise<number> {
    return Math.floor(Math.random() * 20) + 1
  }
}

/**
 * The backend in use: the live AI-GM API when `VITE_USE_API=true`, otherwise the
 * offline mock so the UI runs with no backend at all.
 */
export const dungeonMaster: DungeonMasterService =
  import.meta.env.VITE_USE_API === 'true'
    ? new HttpDungeonMasterService()
    : new MockDungeonMasterService()
