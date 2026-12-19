# Démarrage en une commande : backend FastAPI (port 8000) + frontend React/Vite (port 5173)
# Usage : powershell -ExecutionPolicy Bypass -File start.ps1
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

foreach ($f in 'models\sklearn_final.joblib', 'backend\store\history.db') {
    if (-not (Test-Path $f)) { throw "Fichier manquant : $f (voir README, étapes du pipeline)" }
}
if (-not (Test-Path '.venv\Scripts\python.exe')) {
    Write-Host 'Création de l''environnement Python...'
    python -m venv .venv
    .\.venv\Scripts\python -m pip install -q -r backend\requirements.txt
}
if (-not (Test-Path 'frontend\node_modules')) {
    Write-Host 'Installation du frontend...'
    Push-Location frontend; npm install --no-audit --no-fund; Pop-Location
}

$api = Start-Process -PassThru -NoNewWindow .\.venv\Scripts\python.exe -ArgumentList '-m', 'uvicorn', 'backend.app:app', '--host', '127.0.0.1', '--port', '8000'
Write-Host "Backend  : http://127.0.0.1:8000/docs"
Write-Host "Frontend : http://127.0.0.1:5173"
try {
    Push-Location frontend
    npm run dev
} finally {
    Pop-Location
    Stop-Process -Id $api.Id -ErrorAction SilentlyContinue
}
