#!/bin/bash
cd "$(dirname "$0")"
PY=~/miniconda3/envs/toolsafe/bin/python
export KREX_GATE_SPIN_NS=0
export KREX_GATE_PARK_US=2000
for K in 4 8; do
  echo "=== shim_park_K$K ==="
  $PY run_krex.py run --mode shim --concurrency $K \
    --stream runs/main2/stream.json --outdir runs/shim_park_K$K --trials 20 \
    > runs/shim_park_K$K.log 2>&1
  tail -1 runs/shim_park_K$K.log
done
echo "=== shim park matrix done ==="
