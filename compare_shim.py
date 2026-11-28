"""Cross-root comparison for the call-level gate shim (v4).

analyze.py assumes all configs live under one --root; the shim runs are in
runs/ while the v2 baselines (native1/native2/krex/gate_gpu) are in
runs/main2/.  This script reuses analyze.fidelity/ranking/trajectories with
the same paper semantics (Eq.1 P = p95(r)-1, Fig.8/9/10) and adds the
mechanism-level metrics: entry.drain_s, gate_wait_s, region_s, throughput.

Usage: python compare_shim.py [--out runs/shim_compare.json]
"""
import argparse
import json
import os

from analyze import (load_run, pctl, fidelity, ranking, trajectories)

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, 'runs', 'main2')
SHIM = os.path.join(HERE, 'runs')

CONFIGS = [
    # (label, root, dirname)
    ('native2',   BASE, 'native2'),      # run-to-run control
    ('krex_K4',   BASE, 'krex_K4'),      # cooperative drain baseline
    ('krex_K8',   BASE, 'krex_K8'),
    ('gate_gpu_K4', BASE, 'gate_gpu_K4'),  # GPU-only phase gating ablation
    ('gate_gpu_K8', BASE, 'gate_gpu_K8'),
    ('shim_K4',   SHIM, 'shim_K4'),      # call-level submission blocking
    ('shim_K8',   SHIM, 'shim_K8'),
    ('shim_park_K4', SHIM, 'shim_park_K4'),  # same, low-duty wait (spin=0/park=2ms)
    ('shim_park_K8', SHIM, 'shim_park_K8'),
    ('shim_fz_K4', SHIM, 'shim_fz_K4'),   # call-level gate + SIGSTOP freeze
    ('shim_fz_K8', SHIM, 'shim_fz_K8'),
    ('shim_np_K4', SHIM, 'shim_np_K4'),   # call-level gate, NO holder pinning
    ('shim_np_K8', SHIM, 'shim_np_K8'),
]


def entry_stats(recs):
    drain = [r['entry']['drain_s'] for r in recs.values()
             if r.get('correct') and r.get('entry', {}).get('drain_s') is not None]
    gwait = [r['entry']['gate_wait_s'] for r in recs.values()
             if r.get('correct') and r.get('entry', {}).get('gate_wait_s') is not None]
    regs = [r['region_s'] for r in recs.values()
            if r.get('correct') and r.get('region_s') is not None]
    out = {}
    for name, xs in (('drain_s', drain), ('gate_wait_s', gwait), ('region_s', regs)):
        if xs:
            out[name] = {'n': len(xs),
                         'med': round(pctl(xs, 0.5), 4),
                         'p95': round(pctl(xs, 0.95), 4),
                         'max': round(max(xs), 4),
                         'n_gt_0.5s': sum(1 for x in xs if x > 0.5)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(SHIM, 'shim_compare.json'))
    args = ap.parse_args()

    ref_meta, ref_recs = load_run(BASE, 'native1')
    stream = json.load(open(os.path.join(BASE, 'stream.json')))
    pairs = stream['meta']['pairs']

    out = {'ref': 'native1', 'runs': {}}
    print(f'{"config":14s} {"cmds/min":>9s} {"n_ok":>8s} '
          f'{"P(all)%":>8s} {"P>1ms%":>8s} {"med_r":>7s} {"w5%":>6s} '
          f'{"drain_med":>9s} {"drain_p95":>9s} {"drain_max":>9s} '
          f'{"gwait_p95":>9s} {"flips":>6s} {"tau_b":>6s}')
    for label, root, name in CONFIGS:
        d = os.path.join(root, name)
        if not os.path.exists(os.path.join(d, 'meta.json')):
            print(f'{label:14s} (missing, skipped)')
            continue
        meta, recs = load_run(root, name)
        f_all = fidelity(ref_recs, recs)
        f_1ms = fidelity(ref_recs, recs, min_ms=1.0)
        rk = ranking(ref_recs, recs, pairs)
        tj = trajectories(ref_recs, recs)
        es = entry_stats(recs)
        rec = {'meta': meta, 'fidelity_all': f_all, 'fidelity_gt1ms': f_1ms,
               'ranking': rk, 'trajectories': tj, 'entry': es}
        out['runs'][label] = rec
        dr = es.get('drain_s', {})
        gw = es.get('gate_wait_s', {})
        print(f'{label:14s} {meta["cmds_per_min"]:9.2f} '
              f'{meta["n_ok"]:3d}/{meta["n_cmds"]:<3d} '
              f'{f_all["P_p95_pct"]:8.2f} '
              f'{f_1ms["P_p95_pct"] if f_1ms else float("nan"):8.2f} '
              f'{f_all["median_ratio"]:7.4f} {f_all["within_5pct"]:6.3f} '
              f'{dr.get("med", float("nan")):9.4f} '
              f'{dr.get("p95", float("nan")):9.4f} '
              f'{dr.get("max", float("nan")):9.4f} '
              f'{gw.get("p95", float("nan")):9.4f} '
              f'{str(rk["flip_rate"]):>6s} '
              f'{tj["median_tau_b"] if tj else float("nan"):6.3f}')

    # per-band detail for the two shim runs vs krex baselines
    print('\n== per-band P (paper Fig.9), shim vs krex ==')
    for label in ('krex_K4', 'shim_K4', 'shim_park_K4', 'shim_fz_K4', 'shim_np_K4',
                  'krex_K8', 'shim_K8', 'shim_park_K8', 'shim_fz_K8', 'shim_np_K8'):
        rec = out['runs'].get(label)
        if not rec or not rec['fidelity_all']:
            continue
        bs = ' '.join(f'{b}: P={v["P_p95_pct"]:.2f}% med={v["median_ratio"]:.4f} (n={v["n"]})'
                      for b, v in rec['fidelity_all']['bands'].items())
        print(f'{label:12s} {bs}')

    json.dump(out, open(args.out, 'w'), indent=1)
    print(f'\nsaved -> {args.out}')


if __name__ == '__main__':
    main()