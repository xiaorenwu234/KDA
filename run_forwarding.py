"""Forwarding-impact experiment (paper Fig.12).

Repeatedly measures the SAME candidate under native / KREX-serial /
gate-on-GPU / KREX, with two timing protocols:
  single-shot : 1 measured trial per measurement (official discard-first)
  median-of-10: median of 10 measured trials per measurement
Reports the median and p95 timing shift (us) of each configuration
relative to the native median, i.e. the overhead attributable to the
forwarding/protection machinery rather than to run-to-run noise.

Deviation: N=200 measurements per configuration (paper: 896); forwarding
is phase-granular, so no RPC happens inside the timed loop itself.

Usage: python run_forwarding.py --root runs/main2 --n 200
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def pctl(xs, q):
    s = sorted(xs)
    return s[min(len(s) - 1, int(len(s) * q))]


def pick_candidate(root):
    """A medium-duration (~10-20ms) correct candidate from the main run."""
    stream = json.load(open(os.path.join(root, 'stream.json')))
    nat = {}
    p = os.path.join(root, 'native1', 'results.jsonl')
    if os.path.exists(p):
        for ln in open(p):
            r = json.loads(ln)
            if r.get('correct') and r.get('mean_ms'):
                nat[r['cmd_idx']] = r['mean_ms']
    best, best_d = None, 1e9
    for c in stream['commands']:
        ms = nat.get(c['cmd_idx'], c.get('rt_a6000') or 0)
        if 5 <= ms <= 40 and abs(ms - 15) < best_d:
            best, best_d = c, abs(ms - 15)
    if best is None:
        best = stream['commands'][0]
    return best


def run_config(root, tag, mode, K, trials, cand, n, mps=False):
    outdir = os.path.join(root, 'forwarding', tag)
    if os.path.exists(os.path.join(outdir, 'meta.json')):
        return outdir
    os.makedirs(outdir, exist_ok=True)
    cmds = [{'cmd_idx': i, 'id': cand['id'], 'task': cand['task'],
             'ref': cand['ref'], 'cand': cand['cand'],
             'band': cand.get('band', '')} for i in range(n)]
    sp = os.path.join(outdir, 'stream.json')
    json.dump({'meta': {'n_cmds': n, 'n_pairs': 0, 'pairs': []},
               'commands': cmds}, open(sp, 'w'))
    cmd = [PY, os.path.join(HERE, 'run_krex.py'), 'run', '--mode', mode,
           '--concurrency', str(K), '--trials', str(trials),
           '--stream', sp, '--outdir', outdir]
    if mps:
        cmd.append('--mps')
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return outdir


def values(outdir, protocol):
    vs = []
    for ln in open(os.path.join(outdir, 'results.jsonl')):
        r = json.loads(ln)
        s = r.get('samples_ms') or []
        if not r.get('correct') or not s:
            continue
        vs.append(s[0] if protocol == 'single' else pctl(s, 0.5))
    return vs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--n', type=int, default=200)
    args = ap.parse_args()
    cand = pick_candidate(args.root)
    print(f'candidate: {cand["id"]} ({cand["task"]})', flush=True)
    configs = [('native', 'native', 1), ('krex_serial', 'krex', 1),
               ('gate_gpu_K4', 'gate_gpu', 4), ('krex_K4', 'krex', 4)]
    out = {'candidate': cand['id'], 'n': args.n, 'protocols': {}}
    for protocol, trials in (('single', 1), ('median10', 10)):
        vals = {}
        for tag, mode, K in configs:
            t0 = time.time()
            od = run_config(args.root, f'{protocol}_{tag}', mode, K,
                            trials, cand, args.n)
            vals[tag] = values(od, protocol)
            print(f'  {protocol:9s} {tag:12s} n={len(vals[tag]):3d} '
                  f'({time.time() - t0:.0f}s)', flush=True)
        base = pctl(vals['native'], 0.5)
        stats = {}
        for tag, vs in vals.items():
            if not vs:
                continue
            shifts_us = [(v - base) * 1000 for v in vs]
            stats[tag] = {
                'n': len(vs), 'median_ms': round(pctl(vs, 0.5), 4),
                'p95_ms': round(pctl(vs, 0.95), 4),
                'median_shift_us': round(pctl(shifts_us, 0.5), 1),
                'p95_shift_us': round(pctl(shifts_us, 0.95), 1),
                'median_shift_pct': round((pctl(vs, 0.5) / base - 1) * 100, 2)}
        out['protocols'][protocol] = stats
        print(json.dumps(stats, indent=1), flush=True)
    od = os.path.join(args.root, 'forwarding')
    json.dump(out, open(os.path.join(od, 'summary.json'), 'w'), indent=1)
    print(f'saved -> {od}/summary.json')


if __name__ == '__main__':
    main()