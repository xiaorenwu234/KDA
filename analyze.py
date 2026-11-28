"""Analysis for the KREX reproduction (mirrors paper SS6 metrics).

  Q1 region fraction: from the K=1 krex run (KREX-serial), median region
     share of command wall time, fraction of commands <25% (paper Fig.6b).
  Q2 throughput: cmds/min per configuration (paper Fig.7).
  Q3 fidelity: r = t_measured / t_native per command; P = p95(r) - 1
     (paper Eq.1), overall on >1ms commands (Fig.8) and per duration band
     (Fig.9); median ratio; fraction within 5%. A second native run is the
     run-to-run control.
  Ranking: pairwise ordering flips vs native, bucketed by relative gap
     (paper Fig.10a); per-task Kendall tau-b over multi-candidate
     trajectories (paper Fig.10b).
  Extras: full per-band quantiles for box plots (Fig.9), ratio CDF export
     (Fig.8), command-duration distribution and context-creation cost
     (Fig.6a / Fig.2c).

Usage:
  python analyze.py --root runs/main --configs native1,native2,krex_K1,\
krex_K4,gate_gpu_K4,ungated_K4 [--ref native1]
"""
import argparse
import json
import os


def load_run(root, name):
    d = os.path.join(root, name)
    meta = json.load(open(os.path.join(d, 'meta.json')))
    recs = {}
    for line in open(os.path.join(d, 'results.jsonl')):
        r = json.loads(line)
        recs[r['cmd_idx']] = r
    return meta, recs


def pctl(xs, q):
    if not xs:
        return float('nan')
    s = sorted(xs)
    i = min(len(s) - 1, int(len(s) * q))
    return s[i]


def band_of(ms):
    if ms < 0.1:
        return '<0.1ms'
    if ms < 1:
        return '0.1-1ms'
    if ms < 10:
        return '1-10ms'
    return '>=10ms'


def fidelity(ref_recs, run_recs, min_ms=0.0):
    ratios, bands = [], {}
    for ci, rr in run_recs.items():
        nr = ref_recs.get(ci)
        if not (nr and rr.get('correct') and nr.get('correct')):
            continue
        if not rr.get('mean_ms') or not nr.get('mean_ms'):
            continue
        if nr['mean_ms'] < min_ms:
            continue
        r = rr['mean_ms'] / nr['mean_ms']
        ratios.append(r)
        b = band_of(nr['mean_ms'])
        bands.setdefault(b, []).append(r)
    if not ratios:
        return None
    return {'n': len(ratios), 'P_p95_pct': round((pctl(ratios, 0.95) - 1) * 100, 2),
            'median_ratio': round(pctl(ratios, 0.5), 4),
            'within_5pct': round(sum(1 for r in ratios if abs(r - 1) <= 0.05)
                                 / len(ratios), 3),
            'ratios': [round(r, 5) for r in sorted(ratios)],  # CDF (Fig.8)
            'bands': {b: {'n': len(v),
                          'P_p95_pct': round((pctl(v, 0.95) - 1) * 100, 2),
                          'median_ratio': round(pctl(v, 0.5), 4),
                          'q': {q: round(pctl(v, p), 4)  # box plot (Fig.9)
                                for q, p in (('p05', .05), ('p25', .25),
                                             ('p50', .5), ('p75', .75),
                                             ('p95', .95))}}
                      for b, v in sorted(bands.items())}}


def tau_b(xs, ys):
    """Kendall tau-b with tie correction (paper Fig.10b)."""
    n = len(xs)
    c = d = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif (dx > 0) == (dy > 0):
                c += 1
            else:
                d += 1
    den = ((c + d + tx) * (c + d + ty)) ** 0.5
    return (c - d) / den if den else 1.0


def trajectories(ref_recs, run_recs):
    """Per-task multi-candidate ranking correlation (>=3 candidates)."""
    tasks = {}
    for ci, rr in run_recs.items():
        nr = ref_recs.get(ci)
        if not (nr and rr.get('correct') and nr.get('correct')):
            continue
        if not rr.get('mean_ms') or not nr.get('mean_ms'):
            continue
        t = rr.get('task')
        if t:
            tasks.setdefault(t, []).append((nr['mean_ms'], rr['mean_ms']))
    taus = {t: round(tau_b([a for a, _ in v], [b for _, b in v]), 4)
            for t, v in tasks.items() if len(v) >= 3}
    if not taus:
        return None
    vals = sorted(taus.values())
    return {'n_tasks': len(taus), 'median_tau_b': pctl(vals, 0.5),
            'min_tau_b': vals[0], 'per_task': taus}


def ranking(ref_recs, run_recs, pairs):
    buckets = {'<2%': [0, 0], '2-5%': [0, 0], '5-25%': [0, 0], '>=25%': [0, 0]}
    flips = []
    for p in pairs:
        na, nb = ref_recs.get(p['a']), ref_recs.get(p['b'])
        ra, rb = run_recs.get(p['a']), run_recs.get(p['b'])
        if not all(x and x.get('correct') and x.get('mean_ms')
                   for x in (na, nb, ra, rb)):
            continue
        gap = abs(na['mean_ms'] - nb['mean_ms']) / min(na['mean_ms'], nb['mean_ms'])
        b = ('<2%' if gap < 0.02 else '2-5%' if gap < 0.05 else
             '5-25%' if gap < 0.25 else '>=25%')
        ref_sign = 1 if na['mean_ms'] < nb['mean_ms'] else -1
        run_sign = 1 if ra['mean_ms'] < rb['mean_ms'] else -1
        flip = ref_sign != run_sign
        buckets[b][0] += flip
        buckets[b][1] += 1
        if flip:
            flips.append({'pair_id': p['pair_id'], 'gap_pct': round(gap * 100, 2),
                          'native_ms': [na['mean_ms'], nb['mean_ms']],
                          'run_ms': [ra['mean_ms'], rb['mean_ms']]})
    total_f = sum(v[0] for v in buckets.values())
    total_n = sum(v[1] for v in buckets.values())
    return {'n_pairs': total_n, 'flip_rate': round(total_f / total_n, 3) if total_n else None,
            'buckets': {b: {'flips': v[0], 'n': v[1],
                            'rate': round(v[0] / v[1], 3) if v[1] else None}
                        for b, v in buckets.items()},
            'flips': flips}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--configs', required=True)
    ap.add_argument('--ref', default='native1')
    args = ap.parse_args()
    runs = {}
    for name in args.configs.split(','):
        runs[name] = load_run(args.root, name)
    ref_meta, ref_recs = runs[args.ref]
    stream = json.load(open(os.path.join(args.root, 'stream.json')))
    pairs = stream['meta']['pairs']

    out = {'throughput': {}, 'fidelity_vs_' + args.ref: {}, 'ranking': {}}
    print('== Q2 throughput (paper Fig.7) ==')
    print(f'{"config":16s} {"cmds/min":>9s} {"n_ok":>6s} {"wall_s":>8s}')
    for name, (meta, _) in runs.items():
        out['throughput'][name] = meta
        print(f'{name:16s} {meta["cmds_per_min"]:9.2f} '
              f'{meta["n_ok"]:3d}/{meta["n_cmds"]:<3d} {meta["wall_s"]:8.1f}')

    print(f'\n== Q3 fidelity vs {args.ref} (paper Fig.8/9, Eq.1) ==')
    for name, (meta, recs) in runs.items():
        f_all = fidelity(ref_recs, recs)
        f_1ms = fidelity(ref_recs, recs, min_ms=1.0)
        out['fidelity_vs_' + args.ref][name] = {'all': f_all, 'gt1ms': f_1ms}
        if f_all:
            s = (f'{name:16s} n={f_all["n"]:3d} '
                 f'P(all)={f_all["P_p95_pct"]:7.2f}% '
                 f'P(>1ms)={f_1ms["P_p95_pct"] if f_1ms else float("nan"):7.2f}% '
                 f'med={f_all["median_ratio"]:.4f} '
                 f'within5%={f_all["within_5pct"]:.3f}')
            print(s)
            for b, v in f_all['bands'].items():
                print(f'    {b:9s} n={v["n"]:3d} P={v["P_p95_pct"]:8.2f}% '
                      f'med={v["median_ratio"]:.4f}')

    print('\n== ranking flips vs ' + args.ref + ' (paper Fig.10a) ==')
    for name, (meta, recs) in runs.items():
        rk = ranking(ref_recs, recs, pairs)
        out['ranking'][name] = rk
        bs = ' '.join(f'{b}:{v["flips"]}/{v["n"]}' for b, v in rk['buckets'].items())
        print(f'{name:16s} flips={rk["flip_rate"]}  [{bs}]')

    print('\n== per-task Kendall tau-b (paper Fig.10b) ==')
    out['trajectories'] = {}
    for name, (meta, recs) in runs.items():
        tj = trajectories(ref_recs, recs)
        out['trajectories'][name] = tj
        if tj:
            print(f'{name:16s} tasks={tj["n_tasks"]:2d} '
                  f'median_tau_b={tj["median_tau_b"]:.4f} '
                  f'min={tj["min_tau_b"]:.4f}')

    # command duration distribution + context creation cost (Fig.6a/2c)
    walls = [r['wall_s'] for r in ref_recs.values() if r.get('wall_s')]
    ctxs = [r['phase_s']['ctx_create'] for r in ref_recs.values()
            if r.get('phase_s', {}).get('ctx_create') is not None]
    imports = [r['phase_s']['import'] for r in ref_recs.values()
               if r.get('phase_s', {}).get('import') is not None]
    out['command_profile'] = {
        'n': len(walls),
        'wall_s': {q: round(pctl(walls, p), 3) for q, p in
                   (('p25', .25), ('p50', .5), ('p75', .75), ('p95', .95))},
        'ctx_create_s_median': round(pctl(ctxs, 0.5), 3) if ctxs else None,
        'import_s_median': round(pctl(imports, 0.5), 3) if imports else None,
        'pool_start_s': {n: m.get('pool_start_s') for n, (m, _) in runs.items()
                         if m.get('pool_start_s') is not None}}
    print('\n== command profile (paper Fig.6a / Fig.2c) ==')
    print(json.dumps(out['command_profile']))

    # Q1 region fraction from the K=1 krex run if present
    for name, (meta, recs) in runs.items():
        if meta['mode'] == 'krex' and meta['K'] == 1:
            fr = [r['region_frac'] for r in recs.values()
                  if r.get('correct') and 'region_frac' in r]
            if fr:
                q1 = {'n': len(fr), 'median_region_frac': round(pctl(fr, 0.5), 4),
                      'p25': round(pctl(fr, 0.25), 4),
                      'p75': round(pctl(fr, 0.75), 4),
                      'frac_cmds_below_25pct': round(sum(1 for x in fr if x < 0.25) / len(fr), 3),
                      'hist': {b: sum(1 for x in fr if lo <= x < hi)
                               for b, lo, hi in (('<5%', 0, .05), ('5-15%', .05, .15),
                                                 ('15-25%', .15, .25), ('25-50%', .25, .5),
                                                 ('>=50%', .5, 1.01))}}
                out['Q1_region_fraction'] = q1
                print(f'\n== Q1 region fraction ({name}, paper Fig.6b) ==')
                print(json.dumps(q1))
    json.dump(out, open(os.path.join(args.root, 'summary.json'), 'w'), indent=1)
    print(f'\nsaved -> {args.root}/summary.json')


if __name__ == '__main__':
    main()