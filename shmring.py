"""Single-producer / single-consumer shared-memory ring buffer RPC.

Aligns paper SS4.3 mechanism (1) minimal shared-memory transport and
(3) spin-park waiting policy:
  - two rings per (client, context-process) pair: req (client->ctx) and
    rsp (ctx->client); fixed-layout slots, no per-call allocation;
  - send() is one-way fire-and-forget (mechanism 2, asynchronous
    forwarding): the producer writes the slot and returns without waiting
    for a reply, overlapping forwarding with consumer execution;
  - recv() spins briefly (~200us) for an entry and only parks (sleeps)
    if none arrives within the spin interval, so an entry arriving during
    the spin window is consumed without a wake-up cost.

Deviation: forwarding granularity is the whole eval job (phase-level),
not individual driver calls; Python has no futex, so 'park' is a short
sleep rather than futex_wait. SPSC correctness: each counter is written
only by its owner; payload is written before the slot length field
(x86 TSO gives the release ordering), length 0 marks an empty slot.
"""
import json
import os
import struct
import time
from multiprocessing import resource_tracker, shared_memory

HEADER = 128          # two counters, each on its own cache line
SLOT_SIZE = 8192
NSLOTS = 8
SPIN_S = 200e-6
PARK_S = 500e-6


class ShmRing:
    def __init__(self, name, create=False):
        self.size = HEADER + NSLOTS * SLOT_SIZE
        if create:
            try:
                old = shared_memory.SharedMemory(name=name)
                old.close()
                old.unlink()
            except FileNotFoundError:
                pass
            self.shm = shared_memory.SharedMemory(name=name, create=True,
                                                  size=self.size)
            struct.pack_into('<QQ', self.shm.buf, 0, 0, 0)
        else:
            self.shm = shared_memory.SharedMemory(name=name)
        # lifetime is managed explicitly (ctxproc unlinks at shutdown);
        # stop per-process resource trackers from unlinking the segment
        # when a short-lived client exits (classic shared_memory pitfall)
        resource_tracker.unregister(self.shm._name, 'shared_memory')
        self.buf = self.shm.buf
        self.name = name

    def _head(self):
        return struct.unpack_from('<Q', self.buf, 0)[0]

    def _tail(self):
        return struct.unpack_from('<Q', self.buf, 64)[0]

    def _slot(self, i):
        return HEADER + (i % NSLOTS) * SLOT_SIZE

    def send(self, obj):
        """One-way asynchronous submit; returns once the slot is written."""
        data = json.dumps(obj).encode()
        if len(data) + 8 > SLOT_SIZE:
            raise ValueError('ring entry too large')
        t = self._tail()
        off = self._slot(t)
        deadline = time.perf_counter() + SPIN_S
        while struct.unpack_from('<Q', self.buf, off)[0] != 0:
            if time.perf_counter() < deadline:
                continue
            time.sleep(PARK_S)
            deadline = time.perf_counter() + SPIN_S
        self.buf[off + 8:off + 8 + len(data)] = data
        struct.pack_into('<Q', self.buf, off, len(data))  # release
        struct.pack_into('<Q', self.buf, 64, t + 1)

    def recv(self, timeout=None):
        """Request-reply receive with spin-park waiting; None on timeout."""
        h = self._head()
        off = self._slot(h)
        t0 = time.perf_counter()
        deadline = t0 + SPIN_S
        while True:
            n = struct.unpack_from('<Q', self.buf, off)[0]
            if n:
                data = bytes(self.buf[off + 8:off + 8 + n])
                struct.pack_into('<Q', self.buf, off, 0)  # free slot
                struct.pack_into('<Q', self.buf, 0, h + 1)
                return json.loads(data)
            if timeout is not None and time.perf_counter() - t0 > timeout:
                return None
            if time.perf_counter() < deadline:
                continue
            time.sleep(PARK_S)
            deadline = time.perf_counter() + SPIN_S

    def close(self, unlink=False):
        self.buf.release()
        self.shm.close()
        if unlink:
            try:
                self.shm.unlink()
            except FileNotFoundError:
                pass


def ring_names(run_dir, ctx_id):
    base = 'krex_' + os.path.basename(os.path.normpath(run_dir))
    return f'{base}_c{ctx_id}_req', f'{base}_c{ctx_id}_rsp'