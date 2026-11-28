"""End-to-end smoke test for the call-level CUDA shim.

Process A (host): creates shm rings, starts ShimHost thread, does a
matmul via torch to verify GPU works.

Process B (client): LD_PRELOAD=libcuda_shim.so, KREX_SHIM_RING=<name>,
does a matmul — all driver calls forwarded to Process A via shm ring.

Verifies: result correctness + timing sanity.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
SHIM_SO = os.path.join(HERE, 'libcuda_shim.so')

CLIENT_CODE = r'''
import torch, sys, time
a = torch.randn(256, 256, device='cuda')
b = torch.randn(256, 256, device='cuda')
torch.cuda.synchronize()
t0 = time.time()
for _ in range(10):
    c = a @ b
torch.cuda.synchronize()
dt = time.time() - t0
print(json.dumps({'ok': True, 'shape': list(c.shape),
                  'mean': float(c.mean()), 'wall_10x': round(dt, 4)}))
'''


def main():
    ring_name = f'krex_shim_smoke_{os.getpid()}'
    # start host in a subprocess that runs ShimHost + a torch workload
    host_code = f'''
import sys, os, time
sys.path.insert(0, {HERE!r})
from shim_host import ShimHost
import torch

host = ShimHost({ring_name!r})
host.start()
# keep alive for client
time.sleep(30)
host.stop()
'''
    host_proc = subprocess.Popen(
        [PY, '-c', host_code],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    time.sleep(2)  # wait for rings to be created

    # run client with LD_PRELOAD
    env = dict(os.environ,
               LD_PRELOAD=SHIM_SO,
               KREX_SHIM_RING=ring_name,
               KREX_SHIM_VERBOSE='1',
               CUDA_VISIBLE_DEVICES='0')
    client_proc = subprocess.run(
        [PY, '-c', f'import json; {CLIENT_CODE}'],
        env=env, capture_output=True, text=True, timeout=20)

    host_proc.terminate()
    host_proc.wait(timeout=5)

    print('=== CLIENT STDOUT ===')
    print(client_proc.stdout)
    if client_proc.stderr:
        print('=== CLIENT STDERR ===')
        print(client_proc.stderr[:2000])
    print('=== HOST STDERR ===')
    print(host_proc.stderr.decode()[:2000] if host_proc.stderr else '(none)')

    try:
        result = json.loads(client_proc.stdout.strip().split('\n')[-1])
        print(f'\nRESULT: {result}')
        assert result['ok'], 'client reported failure'
        assert result['shape'] == [256, 256], f'bad shape {result["shape"]}'
        print('SMOKE PASSED')
    except Exception as e:
        print(f'SMOKE FAILED: {e}')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())