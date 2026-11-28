"""Shared gate-state page for call-level submission blocking (shim mode).

A single POSIX shm page per run, shared by every ctxproc's CUDA shim and by
region.py.  Layout (little-endian):
    offset 0 : int64 holder_pid   (0 = no holder, else pid of region holder)
    offset 8 : int64 epoch        (incremented on each region entry)

The shim's launch hooks read holder_pid on the fast path (a single volatile
load); a foreign holder means "drain my in-flight work, ack, then block at
call granularity".  region.py publishes/clears holder_pid on enter/exit.

This is the driver-level submission-blocking equivalent (paper SS4.2): instead
of waiting for a sibling to reach a phase boundary (cooperative drain), the
sibling is stopped at its very next kernel launch.
"""
import os
import struct
from multiprocessing import shared_memory, resource_tracker

SIZE = 4096


def name_for(run_dir):
    return 'krex_gate_' + os.path.basename(os.path.normpath(run_dir))


class GatePage:
    def __init__(self, run_dir, create=False):
        self.name = name_for(run_dir)
        if create:
            try:
                self.shm = shared_memory.SharedMemory(
                    name=self.name, create=True, size=SIZE)
            except FileExistsError:
                self.shm = shared_memory.SharedMemory(
                    name=self.name, create=False, size=SIZE)
            resource_tracker.unregister(self.shm._name, 'shared_memory')
            self.shm.buf[:SIZE] = b'\x00' * SIZE
        else:
            self.shm = shared_memory.SharedMemory(
                name=self.name, create=False, size=SIZE)
            resource_tracker.unregister(self.shm._name, 'shared_memory')

    def set_holder(self, pid):
        struct.pack_into('<q', self.shm.buf, 0, int(pid))

    def bump_epoch(self):
        e = struct.unpack_from('<q', self.shm.buf, 8)[0]
        struct.pack_into('<q', self.shm.buf, 8, e + 1)
        return e + 1

    def holder(self):
        return struct.unpack_from('<q', self.shm.buf, 0)[0]

    def close(self):
        try:
            self.shm.close()
        except Exception:
            pass

    def unlink(self):
        try:
            self.shm.unlink()
        except Exception:
            pass