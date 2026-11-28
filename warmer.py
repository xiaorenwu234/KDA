"""KREX-aware clock warmer (DVFS fairness substitute for root clock lock).

RTX 5090 idles at SM 225MHz / mem 405MHz; discrete repeat-timing protocols
with idle gaps measure solo baselines at low P-states (known confound in
this testbed). This process keeps BOTH clock domains high during EVERY
configuration, native included:
  - a tiny 512x512 matmul every ~2ms pins the SM clock (~1% duty);
  - a 64MB device-to-device copy every few cycles generates enough DRAM
    traffic to pin the memory clock (v1's matmul-only load could not).
Total duty stays a few percent; in protected modes the warmer is drained
and frozen inside critical regions like any other tenant. In EVERY mode
(incl. native/ungated) it also stays silent while any measurement loop
runs: workers drop a WARM_PAUSE.<pid> file around time_model, so the
warmer bridges idle gaps only and never contaminates a timed window
(paper semantics: native owns the GPU exclusively; the warmer is
testbed infrastructure, not a tenant).
"""
import argparse
import glob
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402
from region import RegionRuntime  # noqa: E402

SLICE_CPUS = set(range(0, 14)) | set(range(16, 30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--mode', default='krex')
    ap.add_argument('--n', type=int, default=512)
    ap.add_argument('--sleep-ms', type=float, default=2.0)
    ap.add_argument('--copy-mb', type=int, default=64)
    ap.add_argument('--copy-every', type=int, default=2,
                    help='issue the DRAM copy every N cycles')
    args = ap.parse_args()
    os.sched_setaffinity(0, SLICE_CPUS)
    rt = RegionRuntime(args.run_dir, args.mode)
    rt.register()
    a = torch.randn(args.n, args.n, device='cuda')
    b = torch.randn(args.n, args.n, device='cuda')
    src = torch.empty(args.copy_mb * 1024 * 1024 // 4, device='cuda')
    dst = torch.empty_like(src)
    torch.cuda.synchronize()
    stop = os.path.join(args.run_dir, 'STOP_WARM')
    cyc = 0
    while not os.path.exists(stop):
        rt.poll_drain()
        if glob.glob(os.path.join(args.run_dir, 'WARM_PAUSE.*')):
            time.sleep(args.sleep_ms / 1e3)  # measurement window: stay silent
            continue
        a @ b
        if cyc % args.copy_every == 0:
            dst.copy_(src)
        torch.cuda.synchronize()
        cyc += 1
        time.sleep(args.sleep_ms / 1e3)
    rt.unregister()


if __name__ == '__main__':
    main()