"""Context-creation serialization microbenchmark (paper SS2.2 / Fig.2c).

The paper shows CUDA context creation is serialized driver-wide: 64
concurrent creations take >30s on their node. Here we measure N processes
each creating one CUDA context, launched concurrently vs sequentially,
and report per-context latency inflation and total wall time.

Usage: python bench_ctxcreate.py --outdir runs/main2/ctxcreate
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

CHILD = r'''
import json, sys, time
import torch
t = time.time()
_ = torch.zeros(1, device='cuda')
torch.cuda.synchronize()
json.dump({'ctx_s': time.time() - t, 'pid': __import__('os').getpid()},
          open(sys.argv[1], 'w'))
'''


def launch_n(n, outdir, concurrent):
    os.makedirs(outdir, exist_ok=True)
    script = os.path.join(outdir, 'child.py')
    with open(script, 'w') as f:
        f.write(CHILD)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0')
    procs, outs = [], []
    t0 = time.time()
    for i in range(n):
        out = os.path.join(outdir, f'ctx_{i}.json')
        if os.path.exists(out):
            os.remove(out)
        p = subprocess.Popen([PY, script, out], env=env,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        procs.append(p)
        outs.append(out)
        if not concurrent:
            p.wait()
    for p in procs:
        p.wait()
    wall = time.time() - t0
    ctx = []
    for out in outs:
        if os.path.exists(out):
            ctx.append(json.load(open(out))['ctx_s'])
    ctx.sort()
    return {'n': n, 'concurrent': concurrent, 'wall_s': round(wall, 2),
            'n_ok': len(ctx),
            'ctx_s_median': round(ctx[len(ctx) // 2], 3) if ctx else None,
            'ctx_s_max': round(ctx[-1], 3) if ctx else None,
            'ctx_s_all': [round(x, 3) for x in ctx]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', required=True)
    args = ap.parse_args()
    res = {}
    for n in (8, 16):
        res[f'concurrent_{n}'] = launch_n(n, os.path.join(args.outdir, f'c{n}'),
                                          True)
        print(json.dumps(res[f'concurrent_{n}']), flush=True)
    res['serial_4'] = launch_n(4, os.path.join(args.outdir, 's4'), False)
    print(json.dumps(res['serial_4']), flush=True)
    base = res['serial_4']['ctx_s_median']
    for k in ('concurrent_8', 'concurrent_16'):
        if base and res[k]['ctx_s_median']:
            res[k]['inflation_vs_serial'] = round(
                res[k]['ctx_s_median'] / base, 2)
    json.dump(res, open(os.path.join(args.outdir, 'summary.json'), 'w'), indent=1)
    print(f'saved -> {args.outdir}/summary.json')


if __name__ == '__main__':
    main()