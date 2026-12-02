"""Persistent context process (paper SS4.3 context pool, reproduction).

Holds one CUDA context for the whole run and serves benchmarking jobs
sequentially from a file-based inbox, so per-command context creation is
paid once at pool startup instead of on every command. The client process
that submits a job can exit independently; this process persists.

Deviation from the paper: no driver-API shim. GPU calls are forwarded at
phase granularity (the whole eval job runs here) over shared-memory SPSC
rings (shmring.py: one-way async submit + spin-park receive), not at
call granularity. This captures the context-reuse claim and the SS4.3
transport mechanisms, but not call-level interposition (Fig.5).

CPU isolation (paper SS4.2): every tenant is confined to its GPU's CPU
slice; the reserved cores inside the slice are left exclusively to the
in-region holder's submitting threads (tenants run on slice - reserved).

Phases (paper SS2.1): load/compile (CPU) -> build+inputs (GPU, off-region)
-> correctness (GPU, off-region) -> timed loop (GPU, IN critical region).
poll_drain() at every phase boundary (and between ref/cand correctness
forwards) is the cooperative equivalent of driver-level submission blocking.
"""
import argparse
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'coloc'))

import torch  # noqa: E402
from evalcore import (load_module, time_model, summarize,  # noqa: E402
                      _clone_state, _flatten, ATOL, RTOL)
from region import RegionRuntime  # noqa: E402
from shmring import ShmRing, ring_names  # noqa: E402

# one GPU -> one slice: physical cores 0-13 (+HT 16-29); cores 14/15
# (+HT 30/31) are the reserved measurement cores inside the slice
SLICE_CPUS = set(range(0, 14)) | set(range(16, 30))


def check_correct_drainable(rt, ref_model, new_model, get_inputs):
    """evalcore.check_correct with a drain checkpoint between the ref and
    candidate forwards, so a long reference forward does not delay the
    holder's drain ack more than one forward."""
    inputs = [x.cuda() if isinstance(x, torch.Tensor) else x
              for x in get_inputs()]
    with torch.no_grad():
        ref_out = ref_model(*inputs)
        rt.poll_drain()
        new_out = new_model(*inputs)
    ro, no = _flatten(ref_out), _flatten(new_out)
    if len(ro) != len(no):
        return False, 'output structure mismatch'
    for a, b in zip(ro, no):
        if a.shape != b.shape:
            return False, f'shape {tuple(a.shape)} vs {tuple(b.shape)}'
        if not torch.allclose(a.float(), b.float(), atol=ATOL, rtol=RTOL):
            md = (a.float() - b.float()).abs().max().item()
            return False, f'max_diff={md:.4g}'
    return True, ''


def run_job(rt, job):
    torch.manual_seed(0)
    r = {'cmd_idx': job['cmd_idx'], 'id': job['id'], 'compiled': False,
         'correct': False, 'samples_ms': [], 'error': '', 'pid': os.getpid(),
         'phase_s': {}, 'ctx_id': job.get('ctx_id')}
    t0 = time.time()
    r['queue_s'] = round(t0 - job.get('submit_ts', t0), 3)
    ref = cand = rm = nm = None
    try:
        t = time.time()
        ref = load_module(job['ref'], 'kb_ref')
        cand = load_module(job['cand'], 'kb_cand')
        r['phase_s']['load'] = round(time.time() - t, 3)
        rt.poll_drain()
        t = time.time()
        init = ref.get_init_inputs()
        rm = ref.Model(*init).cuda().eval()
        ctor = getattr(cand, 'ModelNew', None) or getattr(cand, 'Model')
        nm = ctor(*init).cuda().eval()
        _clone_state(nm, rm)
        torch.cuda.synchronize()
        r['compiled'] = True
        r['phase_s']['build'] = round(time.time() - t, 3)
        rt.poll_drain()
        t = time.time()
        ok, why = check_correct_drainable(rt, rm, nm, ref.get_inputs)
        torch.cuda.synchronize()
        r['correct'] = ok
        r['phase_s']['correct'] = round(time.time() - t, 3)
        if not ok:
            r['error'] = why
        else:
            rt.poll_drain()
            t = time.time()
            reg0 = rt.region_s
            # silence the clock warmer for the timed window in EVERY mode
            # (in krex/gate_gpu it is drained/frozen anyway; in ungated
            # this pause file is what keeps it out of the measurement)
            pause = os.path.join(rt.dir, f'WARM_PAUSE.{os.getpid()}')
            open(pause, 'w').close()
            try:
                with rt.critical():
                    samples, _ = time_model(nm, ref.get_inputs, job['trials'])
            finally:
                if os.path.exists(pause):
                    os.remove(pause)
            r['phase_s']['time'] = round(time.time() - t, 3)
            r['region_s'] = round(rt.region_s - reg0, 4)
            r['entry'] = dict(rt.last_entry)
            r['samples_ms'] = samples
            r.update(summarize(samples))
    except Exception as ex:
        r['error'] = f'{type(ex).__name__}: {ex}'[:500]
        r['traceback'] = traceback.format_exc()[-1500:]
    finally:
        del rm, nm, ref, cand
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    r['wall_s'] = round(time.time() - t0, 3)
    r['mem_peak_mb'] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
    r['region_frac'] = round(r.get('region_s', 0.0) / r['wall_s'], 4) \
        if r['wall_s'] > 0 else 0.0
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--ctx-id', type=int, required=True)
    ap.add_argument('--mode', required=True,
                    choices=['krex', 'krex_nf', 'shim', 'shim_fz', 'gate_gpu', 'ungated'])
    ap.add_argument('--mem-frac', type=float, default=0.10)
    ap.add_argument('--reserved', default='14,15,30,31')
    ap.add_argument('--shim', action='store_true',
                    help='start call-level CUDA shim host thread')
    args = ap.parse_args()
    # paper SS4.2 freezes sibling process TREES: lead our own group so the
    # holder's SIGSTOP/SIGCONT (region.sig_tree) also covers compile
    # descendants (ninja/ptxas) spawned under this ctxproc. Side effect:
    # terminal Ctrl-C no longer reaches us -- the parent-death check in the
    # main loop covers dispatcher interruption instead.
    os.setpgrp()
    parent = os.getppid()
    os.sched_setaffinity(0, SLICE_CPUS)  # confine tenant to its GPU slice
    torch.cuda.init()
    torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    _ = torch.zeros(1, device='cuda')  # force context creation now
    torch.cuda.synchronize()
    reserved = [int(x) for x in args.reserved.split(',') if x]
    rt = RegionRuntime(args.run_dir, args.mode, reserved)
    rt.register()
    # optional: call-level CUDA shim host (paper SS4.3 Fig.5)
    shim_host = None
    if args.shim:
        from shim_host import ShimHost
        shim_ring_base = f'krex_shim_{os.path.basename(os.path.normpath(args.run_dir))}_c{args.ctx_id}'
        shim_host = ShimHost(shim_ring_base)
        shim_host.start()
        print(f'[ctxproc] shim host started: ring={shim_ring_base}', flush=True)
    req_name, rsp_name = ring_names(args.run_dir, args.ctx_id)
    req = ShmRing(req_name, create=True)
    rsp = ShmRing(rsp_name, create=True)
    ctx_dir = os.path.join(args.run_dir, 'pool', f'ctx{args.ctx_id}')
    os.makedirs(ctx_dir, exist_ok=True)
    with open(os.path.join(ctx_dir, 'ready'), 'w') as f:
        f.write(str(os.getpid()))
    stop = os.path.join(args.run_dir, 'STOP')
    while not os.path.exists(stop):
        if os.getppid() != parent:
            break  # dispatcher died (Ctrl-C etc.); exit instead of lingering
        rt.poll_drain()
        job = req.recv(timeout=0.05)
        if job is None:
            continue
        job['ctx_id'] = args.ctx_id
        r = run_job(rt, job)
        if 'OutOfMemoryError' in r.get('error', ''):
            # fragmentation or a transient sibling peak: retry once clean
            torch.cuda.empty_cache()
            r = run_job(rt, job)
            r['oom_retry'] = True
        rsp.send(r)
    rt.unregister()
    req.close(unlink=True)
    rsp.close(unlink=True)
    if shim_host:
        shim_host.stop()


if __name__ == '__main__':
    main()