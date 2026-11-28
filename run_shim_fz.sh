#!/bin/bash
cd "$(dirname "$0")"
PY=~/miniconda3/envs/toolsafe/bin/python
for K in 4 8; do
  echo "=== shim_fz_K$K ==="
  $PY run_krex.py run --mode shim_fz --concurrency $K \
    --stream runs/main2/stream.json --outdir runs/shim_fz_K$K --trials 20 \
    > runs/shim_fz_K$K.log 2>&1
  tail -1 runs/shim_fz_K$K.log
done
echo "=== shim_fz matrix done ==="
