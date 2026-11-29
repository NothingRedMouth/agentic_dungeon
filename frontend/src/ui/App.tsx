import { lazy, Suspense, useEffect, useRef, useState, type FormEvent } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {
  Activity, ArrowDown, ArrowUp, BookOpen, Check, ChevronDown, CircleHelp,
  Dices, Ellipsis, Map, MessageSquare, Mic, Minus, Moon, MoreHorizontal, Plus, Send,
  Settings2, Sparkles, Sun, Swords, WandSparkles, X, Maximize2,
} from 'lucide-react'
import { characters, useStore } from '../store'
import { dungeonMaster } from '../services/dungeonMaster'
import type { ThemeMode } from '../domain'
const D20Die = lazy(() => import('./D20Die'))

const formatTime = (timestamp: number) => new Intl.DateTimeFormat('ru', { hour: '2-digit', minute: '2-digit' }).format(timestamp)

export default function App() {
  const messages = useStore((state) => state.messages)
  const sendMessage = useStore((state) => state.sendMessage)
  const isGenerating = useStore((state) => state.isGenerating)
  const stopGeneration = useStore((state) => state.stopGeneration)
  const theme = useStore((state) => state.theme)
  const accent = useStore((state) => state.accent)
  const setTheme = useStore((state) => state.setTheme)
  const setAccent = useStore((state) => state.setAccent)
  const customTokens = useStore((state) => state.customTokens)
  const setCustomToken = useStore((state) => state.setCustomToken)
  const clearMessages = useStore((state) => state.clearMessages)
  const [draft, setDraft] = useState('')
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [activeSection, setActiveSection] = useState('chat')
  const [characterOpen, setCharacterOpen] = useState(true)
  const [showScrollButton, setShowScrollButton] = useState(false)
  const [diceRoll, setDiceRoll] = useState<number | null>(null)
  const [rollingDice, setRollingDice] = useState(false)
  const [diceError, setDiceError] = useState('')
  const rollRequestRef = useRef(0)
  const [toast, setToast] = useState('')
  const [quickAction, setQuickAction] = useState(false)
  const [mode, setMode] = useState('От первого лица')
  const [characterDialog, setCharacterDialog] = useState(false)
  const [selectedCharacter, setSelectedCharacter] = useState<string | null>(null)
  const [uiScale, setUiScale] = useState(100)
  const scrollRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    const root = document.documentElement
    root.dataset.theme = theme
    root.dataset.desktop = window.desktop ? 'true' : 'false'
    root.style.setProperty('--accent', accent)
    root.style.setProperty('--ui-scale', `${uiScale / 100}`)
    if (theme === 'custom') {
      Object.entries(customTokens).forEach(([key, value]) => root.style.setProperty(`--custom-${key}`, value))
    }
  }, [theme, accent, customTokens, uiScale])

  useEffect(() => {
    if (!toast) return
    const timeout = window.setTimeout(() => setToast(''), 2600)
    return () => window.clearTimeout(timeout)
  }, [toast])

  useEffect(() => {
    const element = scrollRef.current
    if (element) element.scrollTo({ top: element.scrollHeight, behavior: 'smooth' })
  }, [messages])

  const submit = async (event?: FormEvent) => {
    event?.preventDefault()
    if (!draft.trim() || isGenerating) return
    const content = draft
    setDraft('')
    if (inputRef.current) inputRef.current.style.height = 'auto'
    await sendMessage(content)
  }

  const onScroll = () => {
    const element = scrollRef.current
    if (element) setShowScrollButton(element.scrollHeight - element.scrollTop - element.clientHeight > 240)
  }

  const rollDie = async () => {
    if (rollingDice) return
    const requestId = ++rollRequestRef.current
    setRollingDice(true)
    setDiceRoll(null)
    setDiceError('')
    try {
      const result = await dungeonMaster.rollD20()
      if (requestId !== rollRequestRef.current) return
      if (!Number.isInteger(result) || result < 1 || result > 20) throw new Error('Моковый сервис вернул некорректный результат')
      setDiceRoll(result)
    } catch (error) {
      if (requestId !== rollRequestRef.current) return
      setRollingDice(false)
      setDiceError(error instanceof Error ? error.message : 'Не удалось выполнить бросок')
    }
  }

  const finishDieRoll = (result: number) => {
    if (result !== diceRoll) return
    setRollingDice(false)
    setToast(`Бросок d20: ${result}${result === 20 ? ' · Натуральная 20!' : result === 1 ? ' · Натуральная 1' : ''}`)
  }

  const addCharacter = () => {
    setCharacterDialog(true)
    setToast('Выберите готового героя для отряда')
  }

  const startDictation = () => setToast('Голосовой ввод недоступен в этой демо-версии')

  const insertQuickAction = (text: string) => {
    setDraft((current) => current ? `${current} ${text}` : text)
    setQuickAction(false)
    inputRef.current?.focus()
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand-row">
          <div className="brand-mark"><Dices size={19} strokeWidth={1.8} /></div>
          <div className="brand-copy"><span className="brand-name">TALEKEEPER</span><span className="brand-caption">YOUR STORY, UNFOLDING</span></div>
          <button className="icon-button sidebar-menu" aria-label="Меню" onClick={() => setToast('Дополнительные разделы появятся позже')}><Ellipsis size={19} /></button>
        </div>

        <button className="campaign-card" onClick={() => setToast('Сейчас открыта кампания «Тени над Бринвудом»')}>
          <div className="campaign-art"><div className="art-moon" /><div className="art-mountain mountain-back" /><div className="art-mountain mountain-front" /><span className="art-label">CAMPAIGN · 01</span></div>
          <div className="campaign-info"><span className="eyebrow">ТЕКУЩАЯ КАМПАНИЯ</span><div className="campaign-name">Тени над Бринвудом <ChevronDown size={14} /></div><div className="campaign-meta"><span><Map size={12} /> Северный тракт</span><span>•</span><span>Сессия 08</span></div></div>
        </button>

        <div className="nav-list" aria-label="Разделы">
          <button className={`nav-item ${activeSection === 'chat' ? 'active' : ''}`} onClick={() => setActiveSection('chat')}><MessageSquare size={16} /><span>Чат</span><span className="nav-count">08</span></button>
          <button className={`nav-item ${activeSection === 'journal' ? 'active' : ''}`} onClick={() => setActiveSection('journal')}><BookOpen size={16} /><span>Журнал приключений</span></button>
          <button className={`nav-item ${activeSection === 'map' ? 'active' : ''}`} onClick={() => setActiveSection('map')}><Map size={16} /><span>Карта мира</span></button>
        </div>

        <div className="section-heading"><button onClick={() => setCharacterOpen(!characterOpen)}><span>ОТРЯД</span><ChevronDown size={14} className={characterOpen ? '' : 'rotated'} /></button><button className="tiny-icon" aria-label="Добавить персонажа" onClick={addCharacter}><Plus size={15} /></button></div>
        {characterOpen && <div className="party-list">{characters.map((character) => <button className={`character-row ${selectedCharacter === character.id ? 'character-selected' : ''}`} key={character.id} onClick={() => setSelectedCharacter(selectedCharacter === character.id ? null : character.id)}><span className="character-avatar" style={{ background: character.color }}>{character.initials}</span><span className="character-details"><span className="character-name">{character.name}</span><span className="character-class">{character.className} <span>·</span> Ур. {character.level}</span><span className="health-track"><span style={{ width: `${character.hp / character.maxHp * 100}%` }} /></span></span><span className="health-value">{character.hp}<span>/{character.maxHp}</span></span></button>)}</div>}

        <div className="sidebar-bottom"><button className="profile-row" onClick={() => setToast('Профиль игрока · Алексей')}><span className="profile-avatar">А</span><span className="profile-copy"><b>Алексей</b><small>Мастер игры</small></span><MoreHorizontal size={18} className="muted-icon" /></button></div>
      </aside>

      <main className="main-panel">
        <header className="topbar"><div className="breadcrumbs"><span>ТЕНИ НАД БРИНВУДОМ</span><span className="crumb-separator">/</span><b>ТАВЕРНА «МЕДНЫЙ ГРИФОН»</b></div><div className="topbar-actions"><button className="icon-button" aria-label="Помощь" onClick={() => setToast('Введите действие, бросайте d20 или выберите режим повествования.')}><CircleHelp size={17} /></button><button className={`icon-button ${settingsOpen ? 'selected' : ''}`} aria-label="Настройки интерфейса" onClick={() => setSettingsOpen(!settingsOpen)}><Settings2 size={17} /></button><div className="window-controls"><button aria-label="Свернуть" onClick={() => window.desktop?.minimize?.()}><Minus size={14} /></button><button aria-label="Развернуть" onClick={() => window.desktop?.maximize?.()}><Maximize2 size={13} /></button><button aria-label="Закрыть" onClick={() => window.desktop?.close?.()}><X size={14} /></button></div></div></header>

        {activeSection !== 'chat' && <div className="section-placeholder"><div className="placeholder-icon">{activeSection === 'map' ? <Map /> : <BookOpen />}</div><span className="eyebrow">СКОРО В ПРИКЛЮЧЕНИИ</span><h2>{activeSection === 'map' ? 'Карта мира' : 'Журнал приключений'}</h2><p>Этот раздел можно подключить к кампании, когда определится формат данных.</p><button className="text-button" onClick={() => setActiveSection('chat')}>Вернуться в чат <ArrowUp size={14} /></button></div>}

        {activeSection === 'chat' && <>
          <div className="chat-heading"><div><div className="location-kicker"><span className="location-dash" /> СЕВЕРНЫЙ ТРАКТ <span className="location-dash" /></div><h1>Медный грифон</h1><p>Бринвуд · Поздний вечер, 14 октября</p></div><button className="scene-button" onClick={() => setToast('Сцена 04 · Трактир «Медный грифон»')}><span className="scene-icon"><Sparkles size={15} /></span><span><b>Сцена 04</b><small>Сумерки сгущаются</small></span><ChevronDown size={15} /></button></div>

          <div className="chat-scroll" ref={scrollRef} onScroll={onScroll}>
            <div className="date-divider"><span>СЕГОДНЯ · 20:36</span></div>
            <div className="scene-divider"><span /><span className="scene-divider-icon"><WandSparkles size={12} /></span><span /></div>
            <div className="story-note"><span className="story-note-icon"><Activity size={13} /></span><span>Сцена началась</span><span className="story-note-line" /><span className="story-note-location">Таверна «Медный грифон»</span></div>
            {messages.map((message) => message.role === 'assistant' ? <article className="message dm-message" key={message.id}><div className="dm-portrait"><Dices size={19} /></div><div className="message-content-wrap"><div className="message-meta"><b>ДАНЖЕН МАСТЕР</b><span className="message-dot">·</span><time>{formatTime(message.createdAt)}</time><button className="message-more" aria-label="Действия»" onClick={() => { void navigator.clipboard?.writeText(message.content); setToast('Сообщение скопировано') }}><MoreHorizontal size={16} /></button></div><div className="prose"><ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content || '…'}</ReactMarkdown>{isGenerating && message === messages[messages.length - 1] && <span className="typing-cursor" />}</div></div></article> : <article className="message player-message" key={message.id}><div className="player-avatar">А</div><div className="message-content-wrap"><div className="message-meta"><b>АЛЕКСЕЙ</b><span className="message-dot">·</span><time>{formatTime(message.createdAt)}</time></div><div className="prose"><ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content}</ReactMarkdown></div></div></article>)}
            {isGenerating && <div className="generating-row"><span className="generating-spinner" /><span>Мастер плетёт историю</span><span className="typing-dots"><i /><i /><i /></span></div>}
            <div className="bottom-anchor" />
          </div>
          <AnimatePresence>{(rollingDice || diceRoll !== null || diceError) && <motion.div className="dice-overlay" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} role="status"><div className="dice-stage"><Suspense fallback={<div className="d20-loading" aria-label="Загрузка кубика" />}><D20Die result={diceRoll} rolling={rollingDice} onResult={finishDieRoll} /></Suspense><motion.div className="dice-result" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }}><span className="dice-result-label">{diceError ? 'ОШИБКА БРОСКА' : rollingDice ? 'БРОСОК D20' : 'РЕЗУЛЬТАТ'}</span><span className="dice-result-value">{diceRoll ?? (diceError ? '!' : '···')}</span><span className="dice-result-caption">{diceError || (diceRoll === 20 ? 'КРИТИЧЕСКИЙ УСПЕХ' : diceRoll === 1 ? 'КРИТИЧЕСКИЙ ПРОВАЛ' : rollingDice ? 'КОСТЬ БРОШЕНА' : 'D20')}</span>{!rollingDice && <button onClick={() => { rollRequestRef.current += 1; setDiceRoll(null); setDiceError('') }} aria-label="Закрыть результат"><X size={15} /></button>}</motion.div></div></motion.div>}</AnimatePresence>
          {diceRoll === null && <div className="dice-roll-trigger" aria-hidden="true" />}{quickAction && <div className="quick-actions">{['Осмотреться', 'Скрытно подойти', 'Подготовить оружие'].map((action) => <button key={action} onClick={() => insertQuickAction(action)}>{action}</button>)}</div>}
          {showScrollButton && <button className="scroll-bottom" aria-label="Вниз" onClick={() => scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' })}><ArrowDown size={16} /></button>}

          <div className="composer-area"><form className="composer" onSubmit={submit}><div className="composer-top"><span className="composer-role"><span className="role-dot" /> ДЕЙСТВИЕ ИГРОКА</span><span className="composer-shortcut">↵ отправить <span>·</span> ⇧↵ новая строка</span></div><textarea ref={inputRef} rows={1} value={draft} placeholder="Что будете делать?" onChange={(event) => { setDraft(event.target.value); event.currentTarget.style.height = 'auto'; event.currentTarget.style.height = `${Math.min(event.currentTarget.scrollHeight, 156)}px` }} onKeyDown={(event) => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); void submit() } }} />
            <div className="composer-bottom"><div className="composer-tools"><button type="button" className={`tool-button dice-button ${rollingDice ? 'rolling' : ''}`} aria-label="Бросок кубика d20" title="Бросок кубика d20" onClick={() => { void rollDie() }} disabled={rollingDice}><Dices size={16} /></button><button type="button" className={`tool-button ${quickAction ? 'selected' : ''}`} aria-label="Быстрые действия" title="Быстрые действия" onClick={() => setQuickAction(!quickAction)}><Swords size={16} /></button><span className="tool-divider" /><button type="button" className="tool-button mic-button" aria-label="Голосовой ввод»" onClick={startDictation}><Mic size={16} /></button><button type="button" className="mode-select" onClick={() => setMode(mode === 'От первого лица' ? 'Рассказ мастера' : 'От первого лица')}><WandSparkles size={14} /><span>{mode}</span><ChevronDown size={13} /></button></div><div className="send-tools">{isGenerating ? <button type="button" className="stop-button" onClick={stopGeneration}><span /> Остановить</button> : <button className="send-button" type="submit" disabled={!draft.trim()}><span>Отправить</span><Send size={14} /></button>}</div></div></form><div className="composer-footnote">Shift + Enter — новая строка</div></div>
        </>}
      </main>

      {characterDialog && <div className="dialog-overlay" onClick={() => setCharacterDialog(false)}><section className="character-dialog" onClick={(event) => event.stopPropagation()}><div className="settings-header"><div><span className="eyebrow">НОВЫЙ ГЕРОЙ</span><h2>Добавить в отряд</h2></div><button className="icon-button" onClick={() => setCharacterDialog(false)} aria-label="Закрыть"><X size={17} /></button></div>{['Воин · человек', 'Волшебник · эльф', 'Плут · полурослик'].map((entry, index) => <button key={entry} className="character-choice" onClick={() => { setToast(`${entry.split(' · ')[0]} добавлен в демо-отряд`); setCharacterDialog(false) }}><span className="character-avatar" style={{ background: ['#707f92', '#807392', '#738779'][index] }}>{['В', 'Э', 'П'][index]}</span><span>{entry}</span><Plus size={15} /></button>)}</section></div>}<AnimatePresence>{toast && <motion.div className="toast" role="status" initial={{ opacity: 0, y: 14, scale: .96 }} animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, y: 10 }}>{toast}</motion.div>}</AnimatePresence>{settingsOpen && <><button className="popover-backdrop" aria-label="Закрыть настройки" onClick={() => setSettingsOpen(false)} /><aside className="settings-panel"><div className="settings-header"><div><span className="eyebrow">ПЕРСОНАЛИЗАЦИЯ</span><h2>Настройки интерфейса</h2></div><button className="icon-button" aria-label="Закрыть" onClick={() => setSettingsOpen(false)}><X size={17} /></button></div><section className="settings-section"><div className="settings-label"><span>Масштаб интерфейса</span><small>{uiScale}% · размер текста и элементов</small></div><input className="scale-slider" type="range" min="85" max="120" step="5" value={uiScale} onChange={(event) => setUiScale(Number(event.target.value))} /></section><section className="settings-section"><div className="settings-label"><span>Оформление</span><small>Выберите тему приложения</small></div><div className="theme-options">{([['dark', 'Тёмная', <Moon size={16} />], ['light', 'Светлая', <Sun size={16} />], ['custom', 'Своя', <WandSparkles size={16} />]] as [ThemeMode, string, React.ReactNode][]).map(([value, label, icon]) => <button key={value} onClick={() => setTheme(value)} className={`theme-option ${theme === value ? 'chosen' : ''}`}>{icon}<span>{label}</span>{theme === value && <Check size={13} className="theme-check" />}</button>)}</div></section><section className="settings-section"><div className="settings-label"><span>Цвет акцента</span><small>Кнопки и выделенные элементы</small></div><div className="accent-options">{['#8ca5ff', '#a68cff', '#58b8aa', '#ed7a9b', '#d2a84c'].map((color) => <button key={color} aria-label={`Цвет ${color}`} className={`accent-swatch ${accent === color ? 'current' : ''}`} style={{ '--swatch': color } as React.CSSProperties} onClick={() => setAccent(color)}>{accent === color && <Check size={14} />}</button>)}<label className="custom-color" title="Выбрать свой цвет"><input type="color" value={accent} onChange={(event) => { setAccent(event.target.value); if (theme !== 'custom') setTheme('custom') }} /><Plus size={16} /></label></div></section>{theme === 'custom' && <section className="settings-section"><div className="settings-label"><span>Цветовая схема</span><small>Настройте фон, панели и текст</small></div><div className="token-grid">{([['bg', 'Фон'], ['panel', 'Боковая панель'], ['raised', 'Панели'], ['text', 'Текст']] as const).map(([key, label]) => <label key={key}>{label}<input type="color" value={customTokens[key]} onChange={(event) => setCustomToken(key, event.target.value)} /></label>)}</div></section>}<section className="settings-section"><div className="settings-label"><span>История чата</span><small>Локальная история</small></div><button className="clear-chat-button" onClick={() => { clearMessages(); setSettingsOpen(false) }}>Очистить текущую историю</button></section><div className="settings-footer"><span>TALEKEEPER</span><span>Предварительная версия · 0.1.0</span></div></aside></>}
    </div>
  )
}
