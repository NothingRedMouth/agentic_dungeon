export type ThemeMode = 'light' | 'dark' | 'custom'
export type ThemeTokens = { bg: string; panel: string; raised: string; soft: string; border: string; borderSoft: string; text: string; muted: string; subtle: string }
export type Message = {
  id: string
  role: 'user' | 'assistant' | 'system'
  content: string
  createdAt: number
}

export type Character = {
  id: string
  name: string
  className: string
  level: number
  initials: string
  color: string
  hp: number
  maxHp: number
}
