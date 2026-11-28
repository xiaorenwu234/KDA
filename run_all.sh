#!/usr/bin/env bash
# Full KREX reproduction matrix (single RTX 5090). Run with toolsafe python.
# Same command stream replayed by every configuration; native twice for the
# run-to-run control (paper SS6.4).
set -u
cd "$(dirname "$0")"
PY=~/miniconda3/envs/toolsafe/bin/python
ROOT=runs/main
STREAM=$ROOT/stream.json

run() {  # name mode K [extra flags...]
    local name=$1 mode=$2 k=$3; shift 3
    if [ -f "$ROOT/$name/meta.json" ]; then
        echo "=== skip $name (done) ==="; return
    fi
    echo "=== $name: mode=$mode K=$k $* ==="
    $PY run_krex.py run --mode "$mode" --concurrency "$k" \
        --stream "$STREAM" --outdir "$ROOT/$name" --trials 20 "$@" \
        > "$ROOT/$name.log" 2>&1
    tail -1 "$ROOT/$name.log"
}

mkdir -p "$ROOT"
run native1      native   1
run native2      native   1
run krex_K1      krex     1
run krex_K2      krex     2
run krex_K4      krex     4
run krex_K8      krex     8
run gate_gpu_K4  gate_gpu 4
run ungated_K2   ungated  2
run ungated_K4   ungated  4
run ungated_K8   ungated  8
run krex_K4_mps  krex     4 --mps

echo "=== matrix done ==="
$PY analyze.py --root "$ROOT" \
    --configs native1,native2,krex_K1,krex_K2,krex_K4,krex_K8,gate_gpu_K4,ungated_K2,ungated_K4,ungated_K8,krex_K4_mps \
    | tee "$ROOT/analysis.txt"