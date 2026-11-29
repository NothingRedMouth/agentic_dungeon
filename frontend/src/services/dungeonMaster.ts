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

export const dungeonMaster: DungeonMasterService = new MockDungeonMasterService()
