#!/usr/bin/env bash
# Start the FastAPI backend and Streamlit frontend concurrently.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "Starting CodeDoc AI ..."
echo "  Backend:  http://localhost:8000"
echo "  Frontend: http://localhost:8501"
echo "  API docs: http://localhost:8000/docs"
echo ""

# Backend
PYTHONPATH="$ROOT" python -m uvicorn app.backend.main:app --host 0.0.0.0 --port 8000 --reload --timeout-keep-alive 600 &
BACKEND_PID=$!

sleep 3  # give backend a moment to start

# Frontend
streamlit run app/frontend/streamlit_app.py --server.port 8501 &
FRONTEND_PID=$!

trap "kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; exit" INT TERM
wait
