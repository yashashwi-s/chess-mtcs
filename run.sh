#!/bin/bash
set -e

trap "echo 'Shutting down...'; kill 0; exit" SIGINT SIGTERM EXIT

echo "╔══════════════════════════════════════════════╗"
echo "║  AlphaZero Chess — Headless Training         ║"
echo "╚══════════════════════════════════════════════╝"

NUM_WORKERS=${1:-4}
echo "Workers: $NUM_WORKERS"

mkdir -p ml/checkpoints

# 1. Start ML Server
echo "[1/2] Starting ML Server..."
mamba run -n chess python -m ml.server &
ML_PID=$!
sleep 4

if ! kill -0 $ML_PID 2>/dev/null; then
    echo "ERROR: ML Server failed!"
    exit 1
fi
echo "  ✓ ML Server (PID: $ML_PID)"

# 2. Pre-compile and run Go engine
echo "[2/2] Compiling Go engine..."
export PATH="$PATH:$(/opt/homebrew/bin/go env GOPATH)/bin"
(cd engine && /opt/homebrew/bin/go build -o ../alphazero_engine main/main.go)
echo "  ✓ Compiled"

echo "  Starting $NUM_WORKERS workers..."
./alphazero_engine -n $NUM_WORKERS &
ENGINE_PID=$!

echo ""
echo "╔══════════════════════════════════════════════╗"
echo "║  Training running!                           ║"
echo "║  Stats printed every 30s to this terminal.   ║"
echo "║  Elo estimation every hour.                  ║"
echo "║  Checkpoints: ml/checkpoints/                ║"
echo "║  Press Ctrl+C to stop.                       ║"
echo "╚══════════════════════════════════════════════╝"

wait
