#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
PY=~/miniconda3/envs/toolsafe/bin/python
STREAM=runs/main2/stream.json
for K in 4 8; do
  name=shim_K$K
  if [ -f "runs/$name/meta.json" ]; then echo "=== skip $name ==="; continue; fi
  echo "=== $name ==="
  $PY run_krex.py run --mode shim --concurrency $K --stream "$STREAM" \
      --outdir "runs/$name" --trials 20 > "runs/$name.log" 2>&1
  tail -1 "runs/$name.log"
done
echo "=== shim matrix done ==="
