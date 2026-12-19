#!/usr/bin/env bash
# Démarrage en une commande (macOS / Linux) : backend FastAPI (port 8000) + frontend React/Vite (port 5173)
# Usage : ./start.sh        Arrêt : Ctrl+C
set -euo pipefail
cd "$(dirname "$0")"

for f in models/sklearn_final.joblib backend/store/history.db backend/store/samples.json; do
  if [ ! -f "$f" ]; then
    echo "Fichier manquant : $f (voir README, « Fichiers à récupérer »)" >&2
    exit 1
  fi
done
if ! command -v npm >/dev/null; then
  echo "Node.js est introuvable : installer Node 20 (https://nodejs.org)" >&2
  exit 1
fi

if [ ! -x .venv/bin/uvicorn ]; then
  if ! command -v python3.12 >/dev/null; then
    echo "Python 3.12 est introuvable : l'installer (https://www.python.org)" >&2
    exit 1
  fi
  echo "Création de l'environnement Python..."
  python3.12 -m venv .venv
  .venv/bin/python -m pip install -q -r backend/requirements.txt
fi
if [ ! -d frontend/node_modules ]; then
  echo "Installation du frontend..."
  (cd frontend && npm install --no-audit --no-fund)
fi

.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 &
api=$!
trap 'kill "$api" 2>/dev/null || true' EXIT
trap 'exit 130' INT TERM

echo "Backend  : http://127.0.0.1:8000/docs"
echo "Frontend : http://127.0.0.1:5173"
cd frontend
npm run dev
