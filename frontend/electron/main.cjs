const { app, BrowserWindow, ipcMain } = require('electron')
const path = require('node:path')

const isDev = !app.isPackaged

function createWindow() {
  const window = new BrowserWindow({
    width: 1440,
    height: 920,
    frame: false,
    titleBarStyle: 'hidden',
    minWidth: 820,
    minHeight: 620,
    backgroundColor: '#0c1119',
    title: 'Dungeon Master',
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
    },
  })

  if (isDev) window.loadURL('http://localhost:5180')
  else window.loadFile(path.join(__dirname, '../dist/index.html'))
}

ipcMain.handle('app:version', () => app.getVersion())
ipcMain.on('window:minimize', (event) => BrowserWindow.fromWebContents(event.sender)?.minimize())
ipcMain.on('window:maximize', (event) => {
  const window = BrowserWindow.fromWebContents(event.sender)
  if (window?.isMaximized()) window.unmaximize()
  else window?.maximize()
})
ipcMain.on('window:close', (event) => BrowserWindow.fromWebContents(event.sender)?.close())
app.whenReady().then(() => {
  createWindow()
  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow()
  })
})
app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit()
})
