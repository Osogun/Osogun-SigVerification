const { app, BrowserWindow } = require('electron');
const path = require('path');
const { spawn, exec } = require('child_process');

let mainWindow;
let backendProcess;
const pythonPath = "python";
const backendPath = path.join(__dirname, "backend", "main.py");

function createWindow() {
    backendProcess = spawn(pythonPath, [backendPath]);

    backendProcess.stdout.on('data', (data) => {
        console.log(`[BACKEND STDOUT] ${data}`);
    });
    backendProcess.stderr.on('data', (data) => {
        console.error(`[BACKEND ERROR] ${data}`);
    });
    backendProcess.on('exit', (code) => {
        console.error(`[BACKEND EXIT] Kod zakończenia: ${code}`);
    });

    console.log("Ładowanie frontu z:", path.join(__dirname, 'frontend/build/index.html'));


    mainWindow = new BrowserWindow({
        width: 800,
        height: 600,
        show: true,
        webPreferences: {
            nodeIntegration: true,
            contextIsolation: false,
        },
    });

    mainWindow.loadFile(path.join(__dirname, 'frontend/build/index.html'));

    mainWindow.on('before-quit', () => {
        if (backendProcess) {
            exec(`taskkill /PID ${backendProcess.pid} /F /T`);
            mainWindow = null;
        }
    });
}

app.on('ready', createWindow);
app.on('window-all-closed', () => app.quit());


// netstat -ano | findstr :8000
// taskkill /PID {PID}} /F /T
