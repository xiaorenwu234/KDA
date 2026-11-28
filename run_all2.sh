#!/usr/bin/env bash
# KREX reproduction matrix v2 -- maximally paper-aligned (single RTX 5090).
# Changes vs v1: larger stream (~120 singles + 30 pairs), full K sweep
# {1,2,4,8} for ALL three sharing modes (paper Fig.11), shm-ring RPC,
# CPU-slice confinement, memory-clock warmer, retire-and-replace recovery.
set -u
cd "$(dirname "$0")"
PY=~/miniconda3/envs/toolsafe/bin/python
ROOT=runs/main2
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
if [ ! -f "$STREAM" ]; then
    echo "=== building stream v2 (scale 3, 30 pairs, smoke cache from v1) ==="
    $PY run_krex.py stream --outdir "$ROOT" --scale 3 --n-pairs 30 \
        --smoke-cache runs/main/smoke.jsonl > "$ROOT/stream_build.log" 2>&1
    tail -1 "$ROOT/stream_build.log"
fi

run native1       native   1
run native2       native   1
run krex_K1       krex     1
run krex_K2       krex     2
run krex_K4       krex     4
run krex_K8       krex     8
run gate_gpu_K1   gate_gpu 1
run gate_gpu_K2   gate_gpu 2
run gate_gpu_K4   gate_gpu 4
run gate_gpu_K8   gate_gpu 8
run ungated_K1    ungated  1
run ungated_K2    ungated  2
run ungated_K4    ungated  4
run ungated_K8    ungated  8
run krex_K4_mps   krex     4 --mps

echo "=== matrix done; microbenchmarks ==="
$PY bench_ctxcreate.py --outdir "$ROOT/ctxcreate" > "$ROOT/ctxcreate.log" 2>&1
tail -1 "$ROOT/ctxcreate.log"
$PY run_forwarding.py --root "$ROOT" --n 200 > "$ROOT/forwarding.log" 2>&1
tail -1 "$ROOT/forwarding.log"

echo "=== analysis ==="
$PY analyze.py --root "$ROOT" \
    --configs native1,native2,krex_K1,krex_K2,krex_K4,krex_K8,gate_gpu_K1,gate_gpu_K2,gate_gpu_K4,gate_gpu_K8,ungated_K1,ungated_K2,ungated_K4,ungated_K8,krex_K4_mps \
    | tee "$ROOT/analysis.txt"
echo "=== all done ==="