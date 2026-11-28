#!/usr/bin/env bash
# KREX matrix v3: adds K=16 and call-level shim mode.
set -u
cd "$(dirname "$0")"
PY=~/miniconda3/envs/toolsafe/bin/python
ROOT=runs/main3
STREAM=runs/main2/stream.json   # reuse v2 stream (132 cmds, 30 pairs)

run() {
    local name=$1 mode=$2 k=$3; shift 3
    if [ -f "$ROOT/$name/meta.json" ]; then echo "=== skip $name ==="; return; fi
    echo "=== $name: mode=$mode K=$k $* ==="
    mkdir -p "$ROOT"
    $PY run_krex.py run --mode "$mode" --concurrency "$k" \
        --stream "$STREAM" --outdir "$ROOT/$name" --trials 20 "$@" \
        > "$ROOT/$name.log" 2>&1
    tail -1 "$ROOT/$name.log"
}

mkdir -p "$ROOT"

# --- K=16 configs (mem_frac auto-adjusted to 0.85/16 ≈ 0.053) ---
run krex_K16      krex     16
run gate_gpu_K16  gate_gpu 16
run ungated_K16   ungated  16

# --- Shim mode: call-level CUDA driver forwarding (paper Fig.5) ---
# Run with K=4 as representative concurrency
run krex_K4_shim  krex     4 --shim

echo "=== analysis ==="
$PY analyze.py --root "$ROOT" \
    --configs krex_K16,gate_gpu_K16,ungated_K16,krex_K4_shim \
    --ref native1 2>&1 | tee "$ROOT/analysis.txt" || true

# Also compare shim vs non-shim using v2 native as ref
echo ""
echo "=== shim vs non-shim comparison (using v2 data) ==="
$PY analyze.py --root "$ROOT" \
    --configs krex_K4_shim \
    --ref native1 2>&1 | head -20 || true

echo "=== v3 done ==="