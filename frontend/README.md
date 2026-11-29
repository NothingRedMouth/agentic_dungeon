# Agentic Dungeon — Frontend

[English](README.md) | [Русский](README.ru.md)

The client application for **Agentic Dungeon** — an AI Game Master for D&D 5e. The frontend provides the player-facing session UI: campaign context, party overview, chat with the Game Master, and interactive tabletop tools.

The same React application can run in a browser or as a standalone desktop app through Electron. The current build is a UI prototype backed by a mock Game Master service; the service boundary is in place for the FastAPI integration.

## Architecture

The UI is split into presentation, application state, domain types, and service interfaces. Components consume the service contract rather than depending directly on a particular backend implementation. This keeps the UI independent from the current mock and provides a seam for the real Game Master API.

### Components

| Area | Implementation | What it does |
|------|----------------|--------------|
| UI | React 19 + TypeScript | Session layout, navigation, chat, party panel, settings |
| Build tool | Vite 6 | Development server and production web bundle |
| State | Zustand + `persist` | Chat history, generation state, theme and accent settings |
| Game Master service | `DungeonMasterService` | Contract for replies and D20 rolls; currently backed by a mock implementation |
| 3D rendering | Three.js | D20 geometry, face labels, lighting and rendering |
| Physics | Cannon-es | Rigid-body simulation, collisions and controlled settling |
| Motion | Framer Motion | UI transitions and animated status elements |
| Markdown | React Markdown + remark-gfm | Formatted Game Master and player messages |
| Desktop shell | Electron 33 | Native application window and desktop integration |
| Packaging | electron-builder | Linux, Windows and macOS distribution targets |

## Features

- **Session interface.** Campaign and scene context, player/GM messages, message timestamps and formatted Markdown output.
- **Chat interaction.** Multiline input, Enter-to-send, Shift+Enter for a newline, streaming mock replies, generation cancellation and automatic scrolling.
- **Party overview.** Character cards with class, level and HP indicators. The current party data is static demo data.
- **Quick actions.** Shortcuts for inserting common actions into the message composer.
- **D20 roll.** A 3D twenty-sided die with a physical simulation. The mock service supplies the target result; the physics controller then guides the die toward the corresponding face using forces and torques. The result is shown after the die reaches a stable position.
- **Appearance settings.** Light, dark and custom themes, accent color selection, custom color tokens and UI scaling.
- **Local persistence.** Zustand persist stores the current chat and appearance settings in the browser's local storage.
- **Desktop controls.** Custom window controls and a minimal preload bridge for Electron-only functionality.

The journal and world-map sections are currently placeholders. Voice input is not implemented in this prototype.

## Requirements

- Node.js
- npm

## Running the frontend

Install dependencies from the frontend directory:

```bash
npm install
```

Start the Vite development server:

```bash
npm run dev
```

Vite serves the app at `http://localhost:5173` by default.

Create a production web build:

```bash
npm run build
```

Preview the production build locally:

```bash
npm run preview
```

Run the TypeScript project checks:

```bash
npm run lint
```

`lint` currently runs the TypeScript build checks (`tsc -b`); it is not a separate ESLint configuration.

## Desktop application

Electron wraps the same Vite/React frontend; there is no separate desktop UI implementation.

Start the desktop app in development mode:

```bash
npm run electron:dev
```

This command starts Vite on port `5180`, waits for the development server, and then launches Electron.

Build the web bundle and package the desktop application:

```bash
npm run electron:build
```

Artifacts are written to `release/`. The `electron-builder` configuration declares these targets:

| Platform | Package format |
|----------|----------------|
| Linux | AppImage, DEB |
| Windows | NSIS installer |
| macOS | DMG |

Packaging a target may require the corresponding operating-system build tools and signing configuration. The targets are defined in `package.json`; availability of a ready-to-distribute artifact depends on the build environment.

### Electron security boundary

The main process is implemented in `electron/main.cjs`; `electron/preload.cjs` exposes a small `window.desktop` API to the renderer. The renderer does not receive direct Node.js access: `contextIsolation` is enabled and `nodeIntegration` is disabled.

The preload bridge currently exposes:

- `version()` — application version;
- `minimize()` — minimize the window;
- `maximize()` — toggle maximized state;
- `close()` — close the window.

In a browser, `window.desktop` is absent and the desktop-only controls do not invoke Electron APIs.

## Game Master service and backend integration

The service contract is defined in `src/services/dungeonMaster.ts`:

```ts
export interface DungeonMasterService {
  reply(history: Message[], signal?: AbortSignal): AsyncGenerator<string>
  rollD20(signal?: AbortSignal): Promise<number>
}
```

The current `MockDungeonMasterService` returns predefined narrative fragments as a stream and generates a random D20 result. It is intended for frontend development and UI demonstrations; it does not call the model or the backend API.

The backend currently exposes `POST /api/v1/action` and accepts a player prompt together with the conversation history. Its response contains the generated narrative. A production integration will need an adapter between this HTTP request/response contract and the frontend's `DungeonMasterService` interface. Session persistence and authoritative game state are also expected to be handled by the backend as that part of the system is completed.

## Project layout

```text
src/
  main.tsx                   React entry point
  domain.ts                  Shared frontend types
  store.ts                   Zustand store and local persistence
  services/
    dungeonMaster.ts         Game Master service contract and mock
  ui/
    App.tsx                  Main application interface
    D20Die.tsx               Three.js / Cannon-es D20 widget
    styles.css               Application styles and theme tokens

electron/
  main.cjs                   Electron main process
  preload.cjs                Restricted renderer bridge

index.html                   Vite HTML entry point
vite.config.ts               Vite configuration
package.json                 Scripts, dependencies and packaging targets
```

## Team seams

- **Frontend → backend.** Replace `MockDungeonMasterService` with an API-backed implementation while preserving the UI-facing service contract, or introduce an adapter where the contracts differ.
- **Conversation history.** The current prototype persists chat locally. The backend API accepts client-provided history; session ownership and durable persistence can be connected as the backend contract evolves.
- **Game state.** The party panel currently uses static sample data. Character stats, entities and scene state should be populated from the authoritative session state.
- **Dice.** The current D20 widget visualizes a result supplied by the service. In the integrated game flow, the result must come from the authoritative game logic; the frontend should animate that exact value rather than independently deciding the roll.
- **Desktop distribution.** Electron packaging is configured in `package.json`. Signing, release automation and update delivery can be added as distribution requirements are finalized.
