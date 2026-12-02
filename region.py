"""KREX region-granular exclusivity runtime (single-GPU reproduction).

Implements the paper's in-region exclusivity protocol (SS4.2):
  entry: acquire gate -> block sibling GPU submissions (drain request)
         -> wait siblings drain outstanding GPU work (ack)
         -> freeze sibling process trees (SIGSTOP, krex mode only)
         -> pin holder submitting thread to reserved cores
         -> L2 flush -> run timed code
  exit:  sync -> thaw siblings (SIGCONT) -> unpin -> reopen gate
         (thaw MUST complete before the gate is released, paper SS4.2)

Modes:
  krex     full protocol (GPU gate + drain + freeze + CPU pinning)
  krex_nf  motivation ablation (dir 1): gate + drain + pinning but NO
           SIGSTOP freeze -- siblings keep doing CPU work between drain
           checkpoints; isolates the cost of freezing CPU work
  shim     call-level submission blocking (paper SS4.2 driver-level): the
           CUDA shim interposes every kernel launch and blocks non-holder
           submissions at CALL granularity (gate shm page), replacing the
           phase-boundary cooperative drain.  GPU gate + pin, no SIGSTOP
           (the shim provides the GPU exclusion freeze redundantly gave,
           without the thaw storm).
  gate_gpu GPU-only protection (gate + cooperative drain, no freeze/pin)
  ungated  no protection
  serial   single context process, no siblings (instrumentation only)

Deviations from the paper (documented in report.md): cooperative drain at
phase boundaries instead of driver-level submission blocking; SIGSTOP on
whole sibling processes (same as paper's process-tree freeze); one GPU so
one CPU slice (16 cores / 32 threads, reserved = last 2 physical cores).
"""
import fcntl
import os
import signal
import time


def sig_tree(pid, sig):
    """Signal a sibling's process GROUP when it leads one (paper SS4.2
    freezes the sibling process TREE: ctxproc calls os.setpgrp() at startup
    so its compile descendants -- ninja/ptxas -- are covered too; before
    v5 SIGSTOP hit the bare pid and left those children running). Falls
    back to the bare pid when it is not a group leader, so processes that
    never called setpgrp keep the old per-process semantics."""
    try:
        with open(f'/proc/{pid}/stat') as f:
            pgrp = int(f.read().rsplit(') ', 1)[1].split()[2])
    except (OSError, IndexError, ValueError):
        pgrp = None
    try:
        if pgrp == pid:
            os.killpg(pid, sig)
        else:
            os.kill(pid, sig)
    except ProcessLookupError:
        pass


class RegionRuntime:
    def __init__(self, run_dir, mode, reserved_cpus=()):
        self.dir = run_dir
        self.mode = mode
        self.reserved = set(reserved_cpus)
        self.procs_dir = os.path.join(run_dir, 'procs')
        os.makedirs(self.procs_dir, exist_ok=True)
        self.gate_path = os.path.join(run_dir, 'gate.lock')
        self.drain_path = os.path.join(run_dir, 'drain.request')
        self.pid = os.getpid()
        self._orig_affinity = None
        self.region_s = 0.0
        self.last_entry = {}
        self.gate = None
        # shim_fz = call-level gate + SIGSTOP freeze (ablation: does CPU
        # protection on top of driver-level blocking recover the paper P?)
        self._freeze = mode == 'shim_fz'
        if mode == 'shim_fz':
            mode = 'shim'
            self.mode = mode
        if mode == 'shim':
            from gatepage import GatePage
            self.gate = GatePage(run_dir, create=False)

    # ---- registry -----------------------------------------------------
    def register(self):
        with open(os.path.join(self.procs_dir, f'{self.pid}.pid'), 'w') as f:
            f.write(str(self.pid))

    def unregister(self):
        fp = os.path.join(self.procs_dir, f'{self.pid}.pid')
        if os.path.exists(fp):
            os.remove(fp)

    def siblings(self):
        out = []
        for fn in os.listdir(self.procs_dir):
            if not fn.endswith('.pid'):
                continue
            pid = int(fn[:-4])
            if pid == self.pid:
                continue
            if os.path.exists(f'/proc/{pid}'):
                out.append(pid)
            else:  # stale registration from a dead process
                os.remove(os.path.join(self.procs_dir, fn))
        return out

    # ---- sibling side: drain checkpoint -------------------------------
    def _drain_holder(self):
        try:
            return int(open(self.drain_path).read().strip())
        except (ValueError, OSError):
            return None

    def poll_drain(self):
        """Called at phase boundaries AND while queued on the gate. If a
        holder requests drain, finish current GPU work, ack, then idle (no
        new GPU submissions) until the request disappears. In krex mode we
        get SIGSTOP'd while idle and SIGCONT'd on holder exit.

        Acks are keyed by holder pid (entry epoch, paper SS4.2): consecutive
        holders must each get a fresh ack. Without the epoch key, a sibling
        thawed inside the idle loop would see the NEXT holder's request and
        keep idling without re-acking (the previous holder deleted its ack
        on exit) -> the new holder times out."""
        if self.mode in ('ungated', 'serial'):
            return
        if not os.path.exists(self.drain_path):
            return
        import torch
        torch.cuda.synchronize()
        while os.path.exists(self.drain_path):
            holder = self._drain_holder()
            if holder is None:
                break
            if holder == self.pid:
                break  # our own request (teardown race): never self-wait
            if os.path.exists(os.path.join(self.dir, 'STOP')):
                break  # run shutting down; do not idle-loop forever
            if not os.path.exists(f'/proc/{holder}'):
                break  # holder died; dispatcher recovery will clean up
            ack = os.path.join(self.dir, f'drain.ack.{self.pid}.{holder}')
            if not os.path.exists(ack):
                with open(ack, 'w') as f:
                    f.write('idle')
            time.sleep(0.005)

    # ---- holder side: critical region ---------------------------------
    def _wait_acks(self, sibs, timeout=120.0):
        """Wait for every sibling's ack and return the full sibling set.
        The set is RE-SCANNED while waiting: a context that registers after
        the enter() snapshot (late respawn mid-run) also has to drain and
        get frozen, otherwise its GPU submissions contaminate the timed
        region (pre-v5 snapshot race)."""
        t0 = time.time()
        known = set(sibs)
        while True:
            known.update(self.siblings())
            missing = [p for p in known
                       if not os.path.exists(os.path.join(
                           self.dir, f'drain.ack.{p}.{self.pid}'))]
            if not missing:
                return sorted(known)
            if time.time() - t0 > timeout:
                return None
            time.sleep(0.005)

    def _cleanup_entry(self, sibs):
        for p in sibs:
            ack = os.path.join(self.dir, f'drain.ack.{p}.{self.pid}')
            if os.path.exists(ack):
                os.remove(ack)
        if os.path.exists(self.drain_path):
            os.remove(self.drain_path)

    def enter(self):
        if self.mode in ('ungated', 'serial'):
            self.last_entry = {'gate_wait_s': 0.0, 'drain_s': 0.0,
                               'n_siblings': 0}
            self._sibs = []
            self._t_enter = time.time()
            return
        t0 = time.time()
        lf = open(self.gate_path, 'a+')
        # Non-blocking acquire loop: while queued on the gate we must still
        # answer drain requests from the current holder (a queued waiter
        # has no in-flight region work), otherwise the holder would wait
        # forever for our ack -> deadlock. The paper blocks submissions at
        # the driver level; polling here is our cooperative equivalent.
        while True:
            try:
                fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() - t0 > 600:
                    lf.close()
                    raise TimeoutError('region entry: gate wait timeout')
                self.poll_drain()
                time.sleep(0.005)
        self._gate_file = lf
        gate_wait = time.time() - t0
        # Everything after the flock acquire must release it on failure:
        # a leaked flock (e.g. drain-ack timeout) self-deadlocks the SAME
        # process on its next enter(), since flock is per open-file-
        # description and a fresh open() cannot take the lock it still holds.
        sibs = []
        try:
            if self.mode == 'shim' and self.gate is not None:
                # publish holder so siblings' shim launch hooks block at call
                # granularity (driver-level equivalent of the drain request)
                self.gate.set_holder(self.pid)
                self.gate.bump_epoch()
            sibs = self.siblings()
            t1 = time.time()
            # request always published (even for an empty snapshot): the
            # dynamic _wait_acks rescan admits late-registered siblings
            with open(self.drain_path, 'w') as f:
                f.write(str(self.pid))
            drained = self._wait_acks(sibs)
            if drained is None:
                raise TimeoutError('region entry: siblings failed to drain')
            sibs = drained
            drain_s = time.time() - t1
            if self.mode in ('krex', 'krex_nf', 'shim'):
                if self.mode == 'krex' or self._freeze:
                    for p in sibs:
                        sig_tree(p, signal.SIGSTOP)
                if self.reserved:
                    self._orig_affinity = os.sched_getaffinity(0)
                    os.sched_setaffinity(0, self.reserved)
            import torch
            torch.cuda.synchronize()
            from evalcore import clear_l2_cache
            clear_l2_cache()
            torch.cuda.synchronize()
        except BaseException:
            # v5: clean THIS attempt's sibling set; the pre-v5 expression
            # preferred the stale previous _sibs when sibs was empty, so a
            # retry could pass _wait_acks on leftover acks undrained.
            self._cleanup_entry(sibs if sibs else getattr(self, '_sibs', []))
            if self.mode == 'shim' and self.gate is not None:
                self.gate.set_holder(0)
            if self._orig_affinity is not None:
                os.sched_setaffinity(0, self._orig_affinity)
                self._orig_affinity = None
            fcntl.flock(lf, fcntl.LOCK_UN)
            lf.close()
            self._gate_file = None
            raise
        self.last_entry = {'gate_wait_s': gate_wait, 'drain_s': drain_s,
                           'n_siblings': len(sibs)}
        self._sibs = sibs
        self._t_enter = time.time()

    def exit(self):
        if self.mode in ('ungated', 'serial'):
            self.region_s += time.time() - self._t_enter
            return
        import torch
        torch.cuda.synchronize()
        sibs = getattr(self, '_sibs', [])
        if self.mode == 'shim':
            if self._freeze:
                for p in sibs:   # thaw BEFORE clearing holder (krex ordering)
                    sig_tree(p, signal.SIGCONT)
            if self.gate is not None:
                self.gate.set_holder(0)  # wake call-blocked siblings
            if self._orig_affinity is not None:
                os.sched_setaffinity(0, self._orig_affinity)
                self._orig_affinity = None
        elif self.mode in ('krex', 'krex_nf'):
            if self.mode == 'krex':
                for p in sibs:
                    sig_tree(p, signal.SIGCONT)
            if self._orig_affinity is not None:
                os.sched_setaffinity(0, self._orig_affinity)
                self._orig_affinity = None
        self._cleanup_entry(sibs)
        # gate released only AFTER thaw + cleanup (paper SS4.2 ordering)
        fcntl.flock(self._gate_file, fcntl.LOCK_UN)
        self._gate_file.close()
        self.region_s += time.time() - self._t_enter

    def critical(self):
        rt = self

        class _Ctx:
            def __enter__(self):
                rt.enter()
                return rt

            def __exit__(self, *exc):
                rt.exit()
                return False
        return _Ctx()


def recover(run_dir):
    """Dispatcher-side cleanup after a holder dies mid-region (paper SS4.2:
    confirm holder work ended -> thaw siblings -> reclaim gate). flock is
    released by the kernel on process death, so only drain/freeze state
    needs repair. Returns True if a stale request was cleaned."""
    drain = os.path.join(run_dir, 'drain.request')
    if not os.path.exists(drain):
        return False
    try:
        holder = int(open(drain).read().strip())
    except (ValueError, OSError):
        holder = -1
    if holder >= 0 and os.path.exists(f'/proc/{holder}'):
        return False  # holder alive; not ours to clean
    procs_dir = os.path.join(run_dir, 'procs')
    if os.path.isdir(procs_dir):
        for fn in os.listdir(procs_dir):
            if fn.endswith('.pid'):
                try:
                    sig_tree(int(fn[:-4]), signal.SIGCONT)
                except ValueError:
                    pass
    # clear the call-level gate holder too (shim mode) so blocked launches
    # wake even if they missed the /proc liveness check
    try:
        from gatepage import GatePage
        gp = GatePage(run_dir, create=False)
        gp.set_holder(0)
        gp.close()
    except Exception:
        pass
    for fn in os.listdir(run_dir):
        if fn.startswith('drain.'):
            try:
                os.remove(os.path.join(run_dir, fn))
            except OSError:
                pass
    return True
