"""KREX reproduction dispatcher / experiment driver (single RTX 5090).

Subcommands:
  stream  Build a fixed benchmarking-command stream from coloc/catalog.json
          (stratified smoke selection + close-gap pairs for the ranking
          experiment). The SAME stream is replayed by every configuration.
  run     Execute one configuration:
            --mode native    E2 command-granular exclusivity: fresh process
                             per command, strictly sequential (K=1).
            --mode krex      E3 region-granular exclusivity, K concurrent
                             commands via persistent context pool.
                             K=1 == paper's KREX-serial.
            --mode gate_gpu  ablation: GPU gate + drain only (no freeze/pin)
            --mode ungated   ablation: unprotected sharing

Usage (toolsafe python):
  python run_krex.py stream --outdir runs/main
  python run_krex.py run --mode native --stream runs/main/stream.json \
      --outdir runs/main/native1
  python run_krex.py run --mode krex --concurrency 4 \
      --stream runs/main/stream.json --outdir runs/main/krex_K4

Outputs per run dir: results.jsonl (one record per command), meta.json
(throughput), pool/ + gate/drain state, ctx logs.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
sys.path.insert(0, HERE)
import region  # noqa: E402
import gatepage  # noqa: E402


def env(extra=None):
    e = dict(os.environ)
    e['TRITON_CACHE_DIR'] = os.path.join(ROOT, 'coloc', '.triton_cache')
    e['TORCHINDUCTOR_CACHE_DIR'] = os.path.join(ROOT, 'coloc', '.inductor_cache')
    e['CUDA_VISIBLE_DEVICES'] = '0'
    if extra:
        e.update(extra)
    return e


# motivation dir 1 cold-compile amplification: when set, env() points all
# compilation caches at fresh per-run dirs so every command pays full JIT
COLD_CACHE_DIRS = None


def env_cold():
    e = env()
    if COLD_CACHE_DIRS:
        e['TRITON_CACHE_DIR'] = COLD_CACHE_DIRS['triton']
        e['TORCHINDUCTOR_CACHE_DIR'] = COLD_CACHE_DIRS['inductor']
        e['TORCH_EXTENSIONS_DIR'] = COLD_CACHE_DIRS['ext']
    return e


def ensure_mps():
    r = subprocess.run(['bash', '-c', 'echo get_server_list | nvidia-cuda-mps-control'],
                       capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        # try with custom log dir (no root needed)
        env = dict(os.environ, CUDA_MPS_LOG_DIRECTORY='/tmp/nvidia-mps')
        os.makedirs('/tmp/nvidia-mps', exist_ok=True)
        subprocess.run(['nvidia-cuda-mps-control', '-d'], check=True, env=env)
        time.sleep(3)
    print('MPS daemon running', flush=True)


def stop_mps():
    subprocess.run(['bash', '-c', 'echo quit | nvidia-cuda-mps-control'],
                   capture_output=True, text=True)
    time.sleep(1)


# ---------------------------------------------------------------- stream
def band_of(rt_ms):
    if rt_ms < 0.3:
        return '<0.3'
    if rt_ms < 3:
        return '0.3-3'
    if rt_ms < 30:
        return '3-30'
    return '>=30'


def smoke_one(k, outdir, trials=2, timeout=180):
    out = os.path.join(outdir, 'smoke_tmp.json')
    if os.path.exists(out):
        os.remove(out)
    try:
        subprocess.run([PY, os.path.join(HERE, 'native_worker.py'),
                        '--ref', k['ref'], '--cand', k['cand'],
                        '--trials', str(trials), '--out', out],
                       env=env(), timeout=timeout,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.path.exists(out):
            r = json.load(open(out))
            return r.get('correct', False), r
    except subprocess.TimeoutExpired:
        pass
    return False, {}


def build_stream(args):
    os.makedirs(args.outdir, exist_ok=True)
    cat = json.load(open(args.catalog))
    kmap = {k['id']: k for k in cat['kernels']}
    rng = random.Random(args.seed)
    pool = [k for k in cat['kernels'] if k.get('fast', True)]
    rng.shuffle(pool)
    base = {'<0.3': 8, '0.3-3': 12, '3-30': 12, '>=30': 8}
    quotas = {b: n * args.scale for b, n in base.items()}
    got = {b: 0 for b in quotas}
    picked, tried, seen_tasks = [], set(), set()
    # reuse earlier smoke verdicts (same machine, cached compilation)
    cache = {}
    if args.smoke_cache and os.path.exists(args.smoke_cache):
        for ln in open(args.smoke_cache):
            try:
                e = json.loads(ln)
                cache[e['id']] = e
            except (json.JSONDecodeError, KeyError):
                pass
    logf = open(os.path.join(args.outdir, 'smoke.jsonl'), 'a')

    def smoke(k):
        if k['id'] in cache:
            e = cache[k['id']]
            return e.get('ok', False), {'mean_ms': e.get('mean_ms'),
                                        'error': e.get('error', ''),
                                        'mem_peak_mb': e.get('mem_peak_mb', 0),
                                        'cached': True}
        return smoke_one(k, args.outdir)

    # two passes: prefer task diversity first
    for prefer_diverse in (True, False):
        for k in pool:
            if all(got[b] >= quotas[b] for b in quotas) or \
                    len(tried) >= 250 * args.scale:
                break
            b = band_of(k.get('rt_a6000') or 0)
            if got[b] >= quotas[b] or k['id'] in tried:
                continue
            if prefer_diverse and k['task'] in seen_tasks:
                continue
            tried.add(k['id'])
            ok, r = smoke(k)
            # exclude big-memory tasks: they would OOM under the per-process
            # VRAM cap at high concurrency (paper schedules by memory demand;
            # we simply restrict the stream, documented in report.md)
            if ok and r.get('mem_peak_mb', 0) > 2500:
                ok = False
                r['error'] = f'mem_peak {r.get("mem_peak_mb")}MB > 2500MB cap'
            logf.write(json.dumps({'id': k['id'], 'band': b, 'ok': ok,
                                   'mean_ms': r.get('mean_ms'),
                                   'mem_peak_mb': r.get('mem_peak_mb'),
                                   'error': r.get('error', '')[:200]}) + '\n')
            logf.flush()
            print(f'  smoke {k["id"]} [{b}]: {"OK" if ok else "skip"} '
                  f'({r.get("mean_ms", "?")} ms)', flush=True)
            if ok:
                picked.append({**k, 'band': b})
                got[b] += 1
                seen_tasks.add(k['task'])
        if all(got[b] >= quotas[b] for b in quotas):
            break
    by_id = {k['id']: k for k in picked}
    # close-gap pairs for the ranking experiment (paper Fig.2b / Fig.10)
    pairs = [p for p in cat['pairs']
             if p['a'] in kmap and p['b'] in kmap
             and 0.95 <= p['ratio'] <= 1.08
             and kmap[p['a']].get('fast', True) and kmap[p['b']].get('fast', True)]
    rng.shuffle(pairs)
    chosen_pairs, tried_p = [], 0
    for p in pairs:
        if len(chosen_pairs) >= args.n_pairs or tried_p >= 60 * args.scale:
            break
        tried_p += 1
        ok_both = True
        for side in ('a', 'b'):
            k = kmap[p[side]]
            if k['id'] in by_id:
                continue
            ok, r = smoke(k)
            if ok and r.get('mem_peak_mb', 0) > 2500:
                ok = False
                r['error'] = f'mem_peak {r.get("mem_peak_mb")}MB > 2500MB cap'
            logf.write(json.dumps({'id': k['id'], 'kind': 'pair', 'ok': ok,
                                   'mem_peak_mb': r.get('mem_peak_mb'),
                                   'error': r.get('error', '')[:200]}) + '\n')
            logf.flush()
            print(f'  smoke pair-member {k["id"]}: {"OK" if ok else "skip"}',
                  flush=True)
            if not ok:
                ok_both = False
                break
            by_id[k['id']] = {**k, 'band': band_of(k.get('rt_a6000') or 0)}
        if ok_both:
            chosen_pairs.append(p)
    logf.close()
    # assemble stream: singles first, then pair members not already present
    stream, idx_of = [], {}
    for k in picked:
        idx_of[k['id']] = len(stream)
        stream.append({'cmd_idx': len(stream), 'id': k['id'],
                       'task': k['task'], 'ref': k['ref'], 'cand': k['cand'],
                       'band': k['band'], 'rt_a6000': k.get('rt_a6000')})
    for pi, p in enumerate(chosen_pairs):
        for side in ('a', 'b'):
            k = by_id[p[side]]
            if k['id'] not in idx_of:
                idx_of[k['id']] = len(stream)
                stream.append({'cmd_idx': len(stream), 'id': k['id'],
                               'task': k['task'], 'ref': k['ref'],
                               'cand': k['cand'], 'band': k['band'],
                               'rt_a6000': k.get('rt_a6000')})
            e = stream[idx_of[k['id']]]
            e.setdefault('pairs', []).append({'pair_id': pi, 'side': side})
    meta = {'seed': args.seed, 'n_cmds': len(stream),
            'n_pairs': len(chosen_pairs),
            'pairs': [{'pair_id': pi, 'a': idx_of[p['a']], 'b': idx_of[p['b']],
                       'ratio_recorded': p['ratio']}
                      for pi, p in enumerate(chosen_pairs)]}
    json.dump({'meta': meta, 'commands': stream},
              open(os.path.join(args.outdir, 'stream.json'), 'w'), indent=1)
    print(f'stream: {len(stream)} commands, {len(chosen_pairs)} pairs -> '
          f'{args.outdir}/stream.json', flush=True)


# ---------------------------------------------------------------- run
def start_warmer(rundir, mode):
    stop = os.path.join(rundir, 'STOP_WARM')
    if os.path.exists(stop):
        os.remove(stop)
    return subprocess.Popen(
        [PY, os.path.join(HERE, 'warmer.py'), '--run-dir', rundir,
         '--mode', mode],
        env=env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run_native(args, stream, rundir):
    resf = open(os.path.join(rundir, 'results.jsonl'), 'a')
    n_ok = 0
    t_first = time.time()
    for cmd in stream:
        out = os.path.join(rundir, 'tmp.json')
        if os.path.exists(out):
            os.remove(out)
        t0 = time.time()
        try:
            subprocess.run([PY, os.path.join(HERE, 'native_worker.py'),
                            '--ref', cmd['ref'], '--cand', cmd['cand'],
                            '--trials', str(args.trials),
                            '--cmd-idx', str(cmd['cmd_idx']),
                            '--id', cmd['id'], '--run-dir', rundir,
                            '--out', out],
                           env=env(), timeout=600,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            r = json.load(open(out)) if os.path.exists(out) else \
                {'error': 'no output', 'compiled': False}
        except subprocess.TimeoutExpired:
            r = {'error': 'native worker timeout', 'compiled': False}
        rec = {'mode': 'native', 'K': 1, 't_start': t0, **cmd, **r}
        resf.write(json.dumps(rec) + '\n')
        resf.flush()
        n_ok += bool(r.get('correct'))
        print(f'  native {cmd["cmd_idx"]:3d} {cmd["id"]}: '
              f'{r.get("mean_ms", float("nan")):.4f} ms '
              f'wall={r.get("wall_s", "?")}s', flush=True)
    wall = time.time() - t_first
    resf.close()
    return wall, n_ok


# ------------------------------------------------- memory-aware admission
VRAM_MB = 32607          # RTX 5090


def load_demand(stream, overrides):
    """Per-command VRAM demand (MB), same basis as motivation/sim_mem.py:
    smoke mem_peak_mb; missing entries imputed with the same-band median
    (fallback 953.0).  Returns (demand, n_imputed)."""
    smoke = {}
    for f in ('runs/main/smoke.jsonl', 'runs/main2/smoke.jsonl'):
        p = os.path.join(HERE, f)
        if not os.path.exists(p):
            continue
        for ln in open(p):
            try:
                e = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if e.get('mem_peak_mb'):
                smoke[e['id']] = e['mem_peak_mb']
    smoke.update(overrides or {})
    by_band = {}
    for c in stream:
        m = smoke.get(c['id'])
        if m:
            by_band.setdefault(c.get('band'), []).append(m)
    band_med = {b: sorted(v)[len(v) // 2] for b, v in by_band.items()}
    demand, n_imp = {}, 0
    for c in stream:
        m = smoke.get(c['id'])
        if m is None:
            m = band_med.get(c.get('band'), 953.0)
            n_imp += 1
        demand[c['cmd_idx']] = float(m)
    return demand, n_imp


def run_pool(args, stream, rundir):
    K = args.concurrency
    mode = args.mode
    # leave ~4GB headroom for warmer + fragmentation; small pools get a
    # generous cap (big-reference tasks need up to ~8GB).  With --admission
    # the dispatcher enforces a SHARED VRAM budget instead, so the pool may
    # use the whole 0.85 envelope per process (paper SS4.3 admission).
    budget_mb = 0.0
    demand = {}
    if args.admission:
        demand, n_imp = load_demand(stream, None)
        budget_mb = float(args.mem_budget_mb)
        mem_frac = 0.85
    else:
        n_imp = 0
        mem_frac = min(0.25, 0.85 / K)
    shim_so = os.path.join(HERE, 'libcuda_shim.so')

    def client_env(ctx_id):
        """Env for client process when shim is active: inject LD_PRELOAD."""
        e = env_cold()
        ring_base = f'krex_shim_{os.path.basename(os.path.normpath(rundir))}_c{ctx_id}'
        e['LD_PRELOAD'] = shim_so
        e['KREX_SHIM_RING'] = ring_base
        return e

    def ctx_env():
        """Env for ctxproc.  In --mode shim the ctxproc (which actually runs
        the eval job and submits kernels) loads the gate-mode shim so its
        launches are interposed and blocked at call granularity."""
        e = env_cold()
        if mode in ('shim', 'shim_fz'):
            e['LD_PRELOAD'] = shim_so
            e['KREX_GATE_SHM'] = gatepage.name_for(rundir)
            e['KREX_RUN_DIR'] = rundir
        return e
    ctxprocs, ctx_logs = [], []

    def spawn_ctx(i):
        ctx_dir = os.path.join(rundir, 'pool', f'ctx{i}')
        os.makedirs(ctx_dir, exist_ok=True)
        ready = os.path.join(ctx_dir, 'ready')
        if os.path.exists(ready):
            os.remove(ready)
        log = open(os.path.join(rundir, f'ctx{i}.log'), 'a')
        cmd = [PY, os.path.join(HERE, 'ctxproc.py'), '--run-dir', rundir,
               '--ctx-id', str(i), '--mode', mode, '--mem-frac', str(mem_frac),
               '--reserved', args.reserved]
        if args.shim:
            cmd.append('--shim')
        p = subprocess.Popen(cmd, env=ctx_env(), stdout=log, stderr=log)
        return p, log

    for i in range(K):
        p, log = spawn_ctx(i)
        ctxprocs.append(p)
        ctx_logs.append(log)
    t0 = time.time()
    while time.time() - t0 < 180:
        if all(os.path.exists(os.path.join(rundir, 'pool', f'ctx{i}', 'ready'))
               for i in range(K)):
            break
        if any(p.poll() is not None for p in ctxprocs):
            raise RuntimeError('ctxproc died during startup; see ctx logs')
        time.sleep(0.5)
    else:
        raise RuntimeError('ctxproc pool startup timeout')
    pool_start_s = round(time.time() - t0, 2)
    print(f'pool of {K} contexts ready in {pool_start_s}s '
          f'(mem_frac={mem_frac:.3f})', flush=True)

    resf = open(os.path.join(rundir, 'results.jsonl'), 'a')
    pending = list(stream)
    free = list(range(K))
    inflight = {}  # ctx_id -> dict(proc, cmd, out, t_start)
    respawns = {i: 0 for i in range(K)}
    n_ok = 0
    t_first = None
    last_watch = 0.0
    inuse = 0.0
    peak_inuse = 0.0
    n_forced = 0
    while pending or inflight:
        while free and pending:
            if budget_mb > 0:
                # backfill first-fit (paper SS4.3 admission): admit the
                # earliest pending command whose demand fits the free
                # budget; if the pool is idle, admit head anyway (forward
                # progress even for a command bigger than the budget).
                ci = free.pop(0)
                pick = 0
                for i, c in enumerate(pending):
                    if inuse + demand[c['cmd_idx']] <= budget_mb:
                        pick = i
                        break
                if pick == 0 and inuse > 0 and \
                        inuse + demand[pending[0]['cmd_idx']] > budget_mb:
                    free.insert(0, ci)   # head doesn't fit, ctx stays idle
                    break
                cmd = pending.pop(pick)
                if inuse == 0 and \
                        demand[cmd['cmd_idx']] > budget_mb:
                    n_forced += 1
                inuse += demand[cmd['cmd_idx']]
                peak_inuse = max(peak_inuse, inuse)
            else:
                cmd = pending.pop(0)
                ci = free.pop(0)
            job = {**cmd, 'trials': args.trials, 'run_dir': rundir,
                   'ctx_id': ci}
            jp = os.path.join(rundir, f'job-{cmd["cmd_idx"]}.json')
            json.dump(job, open(jp, 'w'))
            out = os.path.join(rundir, f'out-{cmd["cmd_idx"]}.json')
            t0 = time.time()
            if t_first is None:
                t_first = t0
            proc = subprocess.Popen(
                [PY, os.path.join(HERE, 'client.py'), '--job', jp,
                 '--out', out],
                env=client_env(ci) if args.shim else env_cold(),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            inflight[ci] = {'proc': proc, 'cmd': cmd, 'out': out,
                            't_start': t0, 'job': jp}
        for ci, it in list(inflight.items()):
            if it['proc'].poll() is None:
                if time.time() - it['t_start'] > 660:
                    it['proc'].kill()
                    it['proc'].wait()
                else:
                    continue
            r = {}
            if os.path.exists(it['out']):
                try:
                    r = json.load(open(it['out']))
                except (json.JSONDecodeError, OSError):
                    r = {'error': 'bad client output'}
            if not r:
                r = {'error': 'client died without output', 'compiled': False}
            rec = {'mode': mode, 'K': K, 't_start': it['t_start'],
                   **it['cmd'], **r}
            resf.write(json.dumps(rec) + '\n')
            resf.flush()
            if budget_mb > 0:
                inuse -= demand[it['cmd']['cmd_idx']]
            n_ok += bool(r.get('correct'))
            print(f'  {mode} K{K} ctx{ci} {it["cmd"]["cmd_idx"]:3d} '
                  f'{it["cmd"]["id"]}: {r.get("mean_ms", float("nan")):.4f} ms '
                  f'wall={r.get("wall_s", "?")}s '
                  f'gate={r.get("entry", {}).get("gate_wait_s", 0):.2f}s',
                  flush=True)
            for f in (it['out'], it['job']):
                if os.path.exists(f):
                    os.remove(f)
            del inflight[ci]
            if ctxprocs[ci].poll() is None:
                free.append(ci)
            elif respawns[ci] < 2 and (pending or inflight):
                # retire-and-replace (paper SS4.3 fault recovery): a dead
                # context process is respawned, its CUDA state rebuilt
                respawns[ci] += 1
                print(f'  WARNING: ctx{ci} died; respawning '
                      f'({respawns[ci]}/2)', flush=True)
                ctx_logs[ci].close()
                p, log = spawn_ctx(ci)
                ctxprocs[ci], ctx_logs[ci] = p, log
                t_w = time.time()
                ready = os.path.join(rundir, 'pool', f'ctx{ci}', 'ready')
                while not os.path.exists(ready) and time.time() - t_w < 120:
                    if p.poll() is not None:
                        break
                    time.sleep(0.5)
                if os.path.exists(ready):
                    free.append(ci)
                else:
                    print(f'  WARNING: ctx{ci} respawn failed; pool shrinks',
                          flush=True)
            else:
                print(f'  WARNING: ctx{ci} died; pool shrinks to {len(free)}',
                      flush=True)
        now = time.time()
        if now - last_watch > 1.0:
            last_watch = now
            if region.recover(rundir):
                print('  watchdog: cleaned stale drain request (holder died)',
                      flush=True)
        time.sleep(0.02)
    wall = time.time() - t_first
    resf.close()
    # teardown
    open(os.path.join(rundir, 'STOP'), 'w').close()
    for p in ctxprocs:
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
    for log in ctx_logs:
        log.close()
    admission_stats = None
    if budget_mb > 0:
        admission_stats = {
            'budget_mb': int(budget_mb),
            'n_imputed_demand': n_imp,
            'peak_inuse_mb': round(peak_inuse, 1),
            'n_forced_over_budget': n_forced,
        }
    return wall, n_ok, pool_start_s, admission_stats


def run(args):
    rundir = args.outdir
    os.makedirs(rundir, exist_ok=True)
    # clear stale control files from any earlier interrupted run
    import glob
    for pat in ('WARM_PAUSE.*', 'STOP', 'drain.request', 'drain.ack.*'):
        for f in glob.glob(os.path.join(rundir, pat)):
            os.remove(f)
    # gate page must exist before the warmer and ctxprocs attach (shim mode)
    gate = gatepage.GatePage(rundir, create=True) if args.mode in ('shim', 'shim_fz') else None
    data = json.load(open(args.stream))
    stream = data['commands']
    if args.limit:
        stream = stream[:args.limit]
    mps_started = False
    if args.mps:
        ensure_mps()
        mps_started = True
    elif args.mode != 'native':
        stop_mps()  # pool modes default to plain time-sharing unless --mps
    warmer = start_warmer(rundir, 'ungated' if args.mode in ('native', 'ungated')
                          else args.mode) if not args.no_warmer else None
    t_run0 = time.time()
    extra = {}
    try:
        if args.mode == 'native':
            wall, n_ok = run_native(args, stream, rundir)
        else:
            wall, n_ok, pool_start_s, adm = run_pool(args, stream, rundir)
            extra['pool_start_s'] = pool_start_s
            if adm is not None:
                n_oom = 0
                for ln in open(os.path.join(rundir, 'results.jsonl')):
                    if 'out of memory' in json.loads(ln).get('error', ''):
                        n_oom += 1
                adm['n_oom'] = n_oom
                extra['admission'] = adm
    finally:
        if warmer is not None:
            open(os.path.join(rundir, 'STOP_WARM'), 'w').close()
            try:
                warmer.wait(timeout=30)
            except subprocess.TimeoutExpired:
                warmer.kill()
        if mps_started:
            stop_mps()
        if gate is not None:
            gate.close()
            gate.unlink()
    meta = {'mode': args.mode, 'K': 1 if args.mode == 'native' else args.concurrency,
            'mps': args.mps, 'warmer': not args.no_warmer, 'trials': args.trials,
            'n_cmds': len(stream), 'n_ok': n_ok, 'wall_s': round(wall, 2),
            'cmds_per_min': round(len(stream) / wall * 60, 2),
            'total_run_s': round(time.time() - t_run0, 2), **extra}
    json.dump(meta, open(os.path.join(rundir, 'meta.json'), 'w'), indent=1)
    print(f'done: {meta["cmds_per_min"]} cmds/min, {n_ok}/{len(stream)} ok, '
          f'wall {wall:.1f}s -> {rundir}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='sub', required=True)
    sp = sub.add_parser('stream')
    sp.add_argument('--catalog', default=os.path.join(ROOT, 'coloc', 'catalog.json'))
    sp.add_argument('--outdir', required=True)
    sp.add_argument('--n-pairs', type=int, default=10)
    sp.add_argument('--seed', type=int, default=0)
    sp.add_argument('--scale', type=int, default=1,
                    help='multiply per-band stream quotas')
    sp.add_argument('--smoke-cache', default=None,
                    help='earlier smoke.jsonl to reuse verdicts from')
    rp = sub.add_parser('run')
    rp.add_argument('--mode', required=True,
                    choices=['native', 'krex', 'krex_nf', 'shim', 'shim_fz', 'gate_gpu', 'ungated'])
    rp.add_argument('--concurrency', type=int, default=4)
    rp.add_argument('--reserved', default='14,15,30,31',
                    help='holder pin cores; empty string disables pinning')
    rp.add_argument('--stream', required=True)
    rp.add_argument('--outdir', required=True)
    rp.add_argument('--trials', type=int, default=20)
    rp.add_argument('--mps', action='store_true')
    rp.add_argument('--no-warmer', action='store_true')
    rp.add_argument('--limit', type=int, default=0)
    rp.add_argument('--shim', action='store_true',
                    help='enable call-level CUDA driver shim (LD_PRELOAD)')
    rp.add_argument('--admission', action='store_true',
                    help='memory-aware admission: shared VRAM budget with '
                         'backfill first-fit dispatch (paper SS4.3) instead '
                         'of static 0.85/K per-process caps')
    rp.add_argument('--mem-budget-mb', type=int,
                    default=int(0.85 * VRAM_MB),
                    help='shared VRAM budget for --admission '
                         f'(default 0.85*{VRAM_MB}MB)')
    rp.add_argument('--cold-cache', action='store_true',
                    help='motivation dir 1: fresh compilation caches so '
                         'every command pays full JIT cost')
    args = ap.parse_args()
    if args.sub == 'run' and args.cold_cache:
        global COLD_CACHE_DIRS
        base = os.path.join(args.outdir, 'cold_cache')
        COLD_CACHE_DIRS = {k: os.path.join(base, k)
                           for k in ('triton', 'inductor', 'ext')}
        for d in COLD_CACHE_DIRS.values():
            os.makedirs(d, exist_ok=True)
    if args.sub == 'stream':
        build_stream(args)
    else:
        run(args)


if __name__ == '__main__':
    main()