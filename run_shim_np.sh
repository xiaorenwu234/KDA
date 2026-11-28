#!/bin/bash
cd "$(dirname "$0")"
PY=~/miniconda3/envs/toolsafe/bin/python
for K in 4 8; do
  echo "=== shim_np_K$K ==="
  $PY run_krex.py run --mode shim --concurrency $K --reserved '' \
    --stream runs/main2/stream.json --outdir runs/shim_np_K$K --trials 20 \
    > runs/shim_np_K$K.log 2>&1
  grep '^done' runs/shim_np_K$K.log
done
echo "=== shim_np matrix done ==="
