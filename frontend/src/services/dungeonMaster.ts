import type { Message } from '../domain'

export interface DungeonMasterService {
  reply(history: Message[], signal?: AbortSignal): AsyncGenerator<string>
  rollD20(signal?: AbortSignal): Promise<number>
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
}

/**
 * Live AI-GM backend: posts a player turn to the core FastAPI endpoint
 * (`/api/v1/action`, proxied by Vite to the :8000 core). The core runs the full
 * agent loop — the open-source LLM + RAG `search_rules` over the SRD — and
 * returns the finished narrative, which we pace line-by-line so the UI keeps
 * its "typing" feel. The conversation history is passed through verbatim — the
 * core owns the DM system message and prepends it, so we must not inject one
 * ourselves (a second system message mid-list is rejected by vLLM).
 */
export class HttpDungeonMasterService implements DungeonMasterService {
  async *reply(history: Message[], signal?: AbortSignal): AsyncGenerator<string> {
    const last = history[history.length - 1]
    const prompt = last ? last.content : ''
    const prior = history.slice(0, -1).map((message) => ({
      role: message.role,
      content: message.content,
    }))

    const response = await fetch('/api/v1/action', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, history: prior }),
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
