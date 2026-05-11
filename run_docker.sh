#!/bin/bash
set -e
trap "kill 0; exit" SIGINT SIGTERM EXIT

NUM_WORKERS=${1:-4}
mkdir -p ml/checkpoints

python -m ml.server &
sleep 3

alphazero_engine -n $NUM_WORKERS &

wait
