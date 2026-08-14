#!/bin/bash
# CCTV Face Pipeline — Web App Start

ROOT="$(cd "$(dirname "$0")" && pwd)"

echo "Starting CCTV Face Pipeline..."
echo ""

# Backend
echo "[1/2] Starting FastAPI backend (port 8000)..."
cd "$ROOT"
source venv/bin/activate
cd backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload &
BACKEND_PID=$!

sleep 2

# Frontend
echo "[2/2] Starting React frontend (port 5173)..."
cd "$ROOT/frontend"
npm run dev &
FRONTEND_PID=$!

echo ""
echo "========================================="
echo "  App running at: http://localhost:5173"
echo "  API docs at:    http://localhost:8000/docs"
echo "========================================="
echo ""
echo "Stop చేయడానికి: Ctrl+C"

trap "kill $BACKEND_PID $FRONTEND_PID 2>/dev/null" EXIT
wait
