"""Native baseline worker (paper E2: command-granular exclusivity).

Fresh process per command: pays torch import + CUDA context creation every
time, exactly what the paper's context pool removes. No region runtime;
the dispatcher runs these strictly one at a time (whole-command lease).
Phase timings are instrumented identically to ctxproc for the Q1 region-
fraction comparison (the 'time' phase is what WOULD be a critical region).
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'coloc'))

T_IMPORT0 = time.time()
import torch  # noqa: E402
from evalcore import (load_module, check_correct, time_model, summarize,  # noqa: E402
                      _clone_state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', required=True)
    ap.add_argument('--cand', required=True)
    ap.add_argument('--trials', type=int, default=20)
    ap.add_argument('--cmd-idx', type=int, default=-1)
    ap.add_argument('--id', default='')
    ap.add_argument('--run-dir', default=None,
                    help='if set, silence the clock warmer while timing')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    torch.manual_seed(0)
    r = {'cmd_idx': args.cmd_idx, 'id': args.id, 'compiled': False,
         'correct': False, 'samples_ms': [], 'error': '', 'pid': os.getpid(),
         'phase_s': {'import': round(time.time() - T_IMPORT0, 3)}}
    t0 = time.time()
    rm = nm = None
    try:
        t = time.time()
        _ = torch.zeros(1, device='cuda')  # context creation, timed
        torch.cuda.synchronize()
        r['phase_s']['ctx_create'] = round(time.time() - t, 3)
        t = time.time()
        ref = load_module(args.ref, 'kb_ref')
        cand = load_module(args.cand, 'kb_cand')
        r['phase_s']['load'] = round(time.time() - t, 3)
        t = time.time()
        init = ref.get_init_inputs()
        rm = ref.Model(*init).cuda().eval()
        ctor = getattr(cand, 'ModelNew', None) or getattr(cand, 'Model')
        nm = ctor(*init).cuda().eval()
        _clone_state(nm, rm)
        torch.cuda.synchronize()
        r['compiled'] = True
        r['phase_s']['build'] = round(time.time() - t, 3)
        t = time.time()
        ok, why = check_correct(rm, nm, ref.get_inputs, 1)
        torch.cuda.synchronize()
        r['correct'] = ok
        r['phase_s']['correct'] = round(time.time() - t, 3)
        if not ok:
            r['error'] = why
        else:
            t = time.time()
            pause = None
            if args.run_dir:
                # native owns the GPU exclusively (paper E2): the warmer
                # is testbed infrastructure and must not run while timing
                pause = os.path.join(args.run_dir,
                                     f'WARM_PAUSE.{os.getpid()}')
                open(pause, 'w').close()
            try:
                samples, _ = time_model(nm, ref.get_inputs, args.trials)
            finally:
                if pause and os.path.exists(pause):
                    os.remove(pause)
            r['phase_s']['time'] = round(time.time() - t, 3)
            r['region_s'] = r['phase_s']['time']
            r['samples_ms'] = samples
            r.update(summarize(samples))
    except Exception as ex:
        r['error'] = f'{type(ex).__name__}: {ex}'[:500]
    finally:
        del rm, nm
    r['wall_s'] = round(time.time() - t0, 3)
    r['mem_peak_mb'] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
    r['region_frac'] = round(r.get('region_s', 0.0) / r['wall_s'], 4) \
        if r['wall_s'] > 0 else 0.0
    tmp = args.out + '.tmp'
    json.dump(r, open(tmp, 'w'))
    os.replace(tmp, args.out)


if __name__ == '__main__':
    main()