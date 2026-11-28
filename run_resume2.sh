#!/usr/bin/env bash
# Resume v2 after the warmer measurement-window-silence fix:
# rerun configs whose timed windows saw free-running warmer load.
set -u
cd "$(dirname "$0")"
PY=~/miniconda3/envs/toolsafe/bin/python
ROOT=runs/main2
STREAM=$ROOT/stream.json
run() {
    local name=$1 mode=$2 k=$3; shift 3
    if [ -f "$ROOT/$name/meta.json" ]; then echo "=== skip $name ==="; return; fi
    echo "=== $name ==="
    $PY run_krex.py run --mode "$mode" --concurrency "$k" \
        --stream "$STREAM" --outdir "$ROOT/$name" --trials 20 "$@" \
        > "$ROOT/$name.log" 2>&1
    tail -1 "$ROOT/$name.log"
}
run native1    native  1
run native2    native  1
run ungated_K1 ungated 1
run ungated_K2 ungated 2
run ungated_K4 ungated 4
run ungated_K8 ungated 8
echo "=== forwarding (Fig.12) ==="
$PY run_forwarding.py --root "$ROOT" --n 200 > "$ROOT/forwarding.log" 2>&1
tail -1 "$ROOT/forwarding.log"
echo "=== analysis ==="
$PY analyze.py --root "$ROOT" \
    --configs native1,native2,krex_K1,krex_K2,krex_K4,krex_K8,gate_gpu_K1,gate_gpu_K2,gate_gpu_K4,gate_gpu_K8,ungated_K1,ungated_K2,ungated_K4,ungated_K8,krex_K4_mps \
    | tee "$ROOT/analysis.txt"
echo "=== resume done ==="
