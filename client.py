"""Per-command client process (paper SS3: client + context-process pair).

Runs the CPU-side part of a benchmarking command (read candidate sources,
syntax-compile them -- stands in for the agent-side non-GPU prep), then
forwards the GPU phases to its assigned persistent context process over
shared-memory SPSC rings (shmring.py): the job submit is one-way
asynchronous (fire-and-forget, paper SS4.3 mechanism 2), the result is
collected with spin-park request-reply waiting (mechanism 3). The context
process outlives this client (context reuse, paper SS4.3).

Deliberately does NOT import torch: the client holds no CUDA context, so
command admission never pays context creation. Like every tenant, the
client is confined to the GPU's CPU slice (paper SS4.2).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shmring import ShmRing, ring_names  # noqa: E402

SLICE_CPUS = set(range(0, 14)) | set(range(16, 30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--job', required=True,
                    help='json: cmd fields + run_dir + ctx_id')
    ap.add_argument('--out', required=True)
    ap.add_argument('--timeout', type=float, default=600)
    args = ap.parse_args()
    os.sched_setaffinity(0, SLICE_CPUS)
    job = json.load(open(args.job))
    t0 = time.time()
    # CPU-side prep: read + syntax-compile both sources (no GPU involved)
    prep_err = ''
    try:
        for key in ('ref', 'cand'):
            src = open(job[key]).read()
            compile(src, job[key], 'exec')
    except Exception as ex:
        prep_err = f'prep {type(ex).__name__}: {ex}'[:300]
    prep_s = round(time.time() - t0, 3)
    job['submit_ts'] = time.time()
    req_name, rsp_name = ring_names(job['run_dir'], job['ctx_id'])
    req = ShmRing(req_name)
    rsp = ShmRing(rsp_name)
    req.send(job)  # one-way async forward; no reply awaited
    r = rsp.recv(timeout=args.timeout)
    if r is None:
        r = {'cmd_idx': job['cmd_idx'], 'id': job['id'], 'compiled': False,
             'correct': False, 'error': 'client timeout waiting for ctxproc',
             'samples_ms': []}
    r['prep_s'] = prep_s
    if prep_err:
        r['prep_error'] = prep_err
    r['client_wall_s'] = round(time.time() - t0, 3)
    tmp = args.out + '.tmp'
    json.dump(r, open(tmp, 'w'))
    os.replace(tmp, args.out)
    req.close()
    rsp.close()


if __name__ == '__main__':
    main()