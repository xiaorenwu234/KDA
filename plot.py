"""Figures for the KREX reproduction, mirroring paper Fig.6b/8/9/11.

Run with an env that has matplotlib (e.g. holekv):
  ~/miniconda3/envs/holekv/bin/python plot.py --root runs/main2
Reads summary.json + krex_K1/results.jsonl; writes figs/*.png.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

BANDS = ['<0.1ms', '0.1-1ms', '1-10ms', '>=10ms']
MODES = [('krex', 'KREX', '#1f77b4'), ('gate_gpu', 'gate-on-GPU', '#2ca02c'),
         ('ungated', 'ungated', '#d62728')]


def fig8_cdf(summary, outdir):
    plt.figure(figsize=(6, 4))
    for name, style in (('krex_K4', '-'), ('gate_gpu_K4', '--'),
                        ('ungated_K4', ':'), ('native2', '-.')):
        f = summary['fidelity_vs_native1'].get(name, {}).get('gt1ms')
        if not f or not f.get('ratios'):
            continue
        rs = f['ratios']
        ys = [(i + 1) / len(rs) for i in range(len(rs))]
        plt.plot(rs, ys, style, label=name, lw=1.5)
    plt.xscale('log')
    plt.axvline(1.0, color='gray', lw=0.7)
    plt.xlabel('timing ratio r = t / t_native  (>1ms commands)')
    plt.ylabel('CDF')
    plt.title('Fig.8 style: timing-ratio CDF')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'fig8_cdf.png'), dpi=140)
    plt.close()


def fig9_bands(summary, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, name in zip(axes, ('krex_K4', 'ungated_K4')):
        f = summary['fidelity_vs_native1'].get(name, {}).get('all')
        if not f:
            continue
        for i, b in enumerate(BANDS):
            v = f['bands'].get(b)
            if not v:
                continue
            q = v['q']
            ax.plot([i, i], [q['p05'], q['p95']], color='gray', lw=1)
            ax.add_patch(plt.Rectangle((i - 0.25, q['p25']), 0.5,
                                       q['p75'] - q['p25'],
                                       facecolor='#aec7e8', edgecolor='k'))
            ax.plot([i - 0.25, i + 0.25], [q['p50'], q['p50']], color='k')
            ax.text(i, q['p95'] + 0.02, f'n={v["n"]}', ha='center', fontsize=8)
        ax.axhline(1.0, color='gray', lw=0.7)
        ax.set_xticks(range(len(BANDS)), BANDS)
        ax.set_title(name)
        ax.set_xlabel('native duration band')
        ax.grid(alpha=0.3, axis='y')
    axes[0].set_ylabel('timing ratio r')
    fig.suptitle('Fig.9 style: per-band ratio quantiles (p05-p95 whiskers)')
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, 'fig9_bands.png'), dpi=140)
    plt.close(fig)


def fig11_sweep(summary, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for mode, label, color in MODES:
        ks, tp, ps = [], [], []
        for k in (1, 2, 4, 8):
            name = f'{mode}_K{k}'
            if name not in summary['throughput']:
                continue
            ks.append(k)
            tp.append(summary['throughput'][name]['cmds_per_min'])
            f = summary['fidelity_vs_native1'].get(name, {}).get('gt1ms')
            ps.append(f['P_p95_pct'] if f else float('nan'))
        axes[0].plot(ks, tp, 'o-', color=color, label=label)
        axes[1].plot(ks, ps, 'o-', color=color, label=label)
    nat = summary['throughput'].get('native1', {}).get('cmds_per_min')
    if nat:
        axes[0].axhline(nat, color='k', ls=':', lw=1, label='native')
    axes[0].set_xlabel('command concurrency K')
    axes[0].set_ylabel('throughput (cmds/min)')
    axes[0].set_xscale('log', base=2)
    axes[0].set_xticks([1, 2, 4, 8], ['1', '2', '4', '8'])
    axes[1].set_xlabel('command concurrency K')
    axes[1].set_ylabel('P = p95(r) - 1  (%), >1ms')
    axes[1].set_xscale('log', base=2)
    axes[1].set_xticks([1, 2, 4, 8], ['1', '2', '4', '8'])
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle('Fig.11 style: throughput vs fidelity across concurrency')
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, 'fig11_sweep.png'), dpi=140)
    plt.close(fig)


def fig6b_region(root, outdir):
    p = os.path.join(root, 'krex_K1', 'results.jsonl')
    fr = []
    for ln in open(p):
        r = json.loads(ln)
        if r.get('correct') and 'region_frac' in r:
            fr.append(r['region_frac'] * 100)
    if not fr:
        return
    plt.figure(figsize=(6, 4))
    plt.hist(fr, bins=25, color='#1f77b4', edgecolor='k')
    med = sorted(fr)[len(fr) // 2]
    plt.axvline(med, color='r', ls='--', label=f'median {med:.1f}%')
    plt.xlabel('critical-region share of command wall time (%)')
    plt.ylabel('commands')
    plt.title('Fig.6b style: region fraction (KREX-serial)')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'fig6b_region.png'), dpi=140)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    args = ap.parse_args()
    summary = json.load(open(os.path.join(args.root, 'summary.json')))
    outdir = os.path.join(args.root, 'figs')
    os.makedirs(outdir, exist_ok=True)
    fig8_cdf(summary, outdir)
    fig9_bands(summary, outdir)
    fig11_sweep(summary, outdir)
    fig6b_region(args.root, outdir)
    print(f'figures -> {outdir}/')


if __name__ == '__main__':
    main()