import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import type { Character, Message, ThemeMode } from './domain'
import { dungeonMaster } from './services/dungeonMaster'

const initialMessages: Message[] = [
  {
    id: 'intro', role: 'assistant', createdAt: Date.now() - 1000 * 60 * 4,
    content: 'Дождь барабанит по крышам Бринвуда. В трактире **«Медный грифон»** пахнет дымом и пряным элем.\n\nСедой хозяин наклоняется к вам через стойку: «У старого маяка снова видели огни. Если собираетесь туда — не ходите после заката». За окном вспыхивает молния, и на миг в её свете виден силуэт на холме.\n\n**Что будете делать?**',
  },
]

export const characters: Character[] = [
  { id: 'lyra', name: 'Лира Вейл', className: 'Следопыт', level: 4, initials: 'ЛВ', color: '#637cae', hp: 31, maxHp: 38 },
  { id: 'brom', name: 'Бром Камнедроб', className: 'Воин', level: 4, initials: 'БК', color: '#5d7f82', hp: 42, maxHp: 45 },
  { id: 'elion', name: 'Элион', className: 'Бард', level: 4, initials: 'Э', color: '#786ba4', hp: 24, maxHp: 29 },
  { id: 'mira', name: 'Мира Тихолист', className: 'Друид', level: 4, initials: 'МТ', color: '#668b78', hp: 27, maxHp: 32 },
]

type Store = {
  messages: Message[]
  theme: ThemeMode
  accent: string
  customTokens: Record<string, string>
  isGenerating: boolean
  sendMessage: (content: string) => Promise<void>
  clearMessages: () => void
  setTheme: (theme: ThemeMode) => void
  setAccent: (accent: string) => void
  setCustomToken: (key: string, value: string) => void
  stopGeneration: () => void
}

let activeController: AbortController | undefined

export const useStore = create<Store>()(persist((set, get) => ({
  messages: initialMessages,
  theme: 'dark',
  accent: '#8ca5ff',
  customTokens: { bg: '#11141b', panel: '#171b24', raised: '#1d2330', soft: '#252c3a', border: '#303747', borderSoft: '#252c37', text: '#e4e9f2', muted: '#9aa5b8', subtle: '#747f92' },
  isGenerating: false,
  setTheme: (theme) => set({ theme }),
  setAccent: (accent) => set({ accent }),
  setCustomToken: (key, value) => set((state) => ({ customTokens: { ...state.customTokens, [key]: value } })),
  clearMessages: () => {
    dungeonMaster.reset()
    set({ messages: [] })
  },
  stopGeneration: () => activeController?.abort(),
  sendMessage: async (content) => {
    if (!content.trim() || get().isGenerating) return
    const userMessage: Message = { id: crypto.randomUUID(), role: 'user', content: content.trim(), createdAt: Date.now() }
    const assistantMessage: Message = { id: crypto.randomUUID(), role: 'assistant', content: '', createdAt: Date.now() }
    const history = [...get().messages, userMessage]
    set({ messages: [...history, assistantMessage], isGenerating: true })
    activeController = new AbortController()
    try {
      for await (const chunk of dungeonMaster.reply(history, activeController.signal)) {
        set((state) => ({ messages: state.messages.map((message) => message.id === assistantMessage.id ? { ...message, content: message.content + chunk } : message) }))
      }
    } finally {
      activeController = undefined
      set({ isGenerating: false })
    }
  },
}), { name: 'dungeon-master-session-v2' }))
