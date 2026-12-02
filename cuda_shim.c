/* cuda_shim.c — LD_PRELOAD CUDA driver API interposer (paper SS4.3 Fig.5).
 *
 * Hooks cuLaunchKernel and related driver calls, forwarding them over a
 * shared-memory SPSC ring to a host thread in the context process that
 * executes them on the real GPU.  The client process (which loaded this
 * shim via LD_PRELOAD) never touches the GPU directly; its CUDA context
 * is a phantom maintained by the host.
 *
 * Build: gcc -shared -fPIC -O2 -o libcuda_shim.so cuda_shim.c -ldl -lpthread
 * Use:   KREX_SHIM_RING=<name> LD_PRELOAD=./libcuda_shim.so python ...
 *        KREX_SHIM_BYPASS=1 disables all forwarding (passthrough).
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <pthread.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <errno.h>
#include <cuda.h>

/* ---------------------------------------------------------------- config */
static int g_bypass = 0;          /* KREX_SHIM_BYPASS=1 → passthrough    */
static char g_ring_name[128];     /* KREX_SHIM_RING=<posix shm name>     */
static int g_verbose = 0;         /* KREX_SHIM_VERBOSE=1                 */

/* ---- gate mode (call-level submission blocking, paper SS4.2) ----
 * Enabled by KREX_GATE_SHM=<page name> + KREX_RUN_DIR=<dir>.  Instead of
 * forwarding calls to another process, the shim interposes the local CUDA
 * driver launches and blocks them while a DIFFERENT process holds the
 * region gate.  This is the driver-level equivalent of cooperative drain:
 * a sibling is stopped at its very next kernel launch, not at the next
 * phase boundary.  Real functions are resolved from the SAME private
 * libcuda handle cudart uses (RTLD_NEXT fails: cudart dlopens libcuda with
 * RTLD_LOCAL, so its symbols are not in the global search scope).
 */
static int g_gate_mode = 0;
static char g_run_dir[400];
static volatile int64_t *g_gate_holder = NULL;  /* shm offset 0 */
static void *g_gate_base = NULL;
static pid_t g_mypid = 0;
/* gate-mode wait tuning: spin window before parking, and park sleep.
 * Defaults keep resume latency low; a busy spin costs CPU duty (~28% at
 * 200us/500us) that can interfere with the holder's timed loop, so both
 * are env-tunable (KREX_GATE_SPIN_NS / KREX_GATE_PARK_US). */
static uint64_t g_gate_spin_ns = 200000ULL;  /* = SPIN_NS (defined below) */
static uint64_t g_gate_park_us = 500;        /* = PARK_US */
/* v5 switches (env, read in shim_init before cudart dlsym):
 *  KREX_SHIM_WATCHER=1       -> opt IN the C drain-watcher thread (default
 *                              OFF: on a shared non-MPS GPU a background
 *                              driver-sync thread measurably inflates a
 *                              colocated timed loop — trading the headline
 *                              fidelity metric for faster drain).
 *  KREX_SHIM_NO_SUBMITHOOK=1 -> do not interpose memcpy/memset/graph
 *                              (launch stays gated == v4 behaviour) */
static int g_enable_watcher = 0;
static int g_no_submithook = 0;
static void *g_cuda_handle = NULL;              /* private libcuda handle */

typedef CUresult (*fn_launch_t)(CUfunction, unsigned, unsigned, unsigned,
                                unsigned, unsigned, unsigned,
                                unsigned, CUstream, void**, void**);
typedef CUresult (*fn_launchex_t)(const void*, CUfunction, void**, void**);
typedef CUresult (*fn_ctxsync_t)(void);
static fn_launch_t   g_real_launch   = NULL;
static fn_launchex_t g_real_launchex = NULL;
static fn_ctxsync_t  g_real_ctxsync  = NULL;
static volatile long g_n_blocked = 0;   /* launches that had to block */
static volatile long g_n_gated = 0;     /* total interposed launches  */
static volatile long g_n_watched = 0;   /* acks written by the C watcher */

/* v5 gate coverage: EVERY submission API is interposed, not just launches.
 * Copies / memsets / graph launches reach the GPU without a cuLaunchKernel
 * call, so pre-v5 a sibling could slip work into the holder's timed window
 * between gated launches (visible in --mode shim, which does not freeze). */
typedef CUresult (*fn_memcpy_t)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
typedef CUresult (*fn_memcpy_d2h_t)(void*, CUdeviceptr, size_t, CUstream);
typedef CUresult (*fn_memcpy_h2d_t)(CUdeviceptr, const void*, size_t, CUstream);
typedef CUresult (*fn_memset8_t)(CUdeviceptr, unsigned char, size_t, CUstream);
typedef CUresult (*fn_memset16_t)(CUdeviceptr, unsigned short, size_t, CUstream);
typedef CUresult (*fn_memset32_t)(CUdeviceptr, unsigned int, size_t, CUstream);
typedef CUresult (*fn_graphlaunch_t)(CUgraphExec, CUstream);
static fn_memcpy_t      g_real_memcpy, g_real_memcpy_dtod;
static fn_memcpy_d2h_t  g_real_memcpy_dtoh;
static fn_memcpy_h2d_t  g_real_memcpy_htod;
static fn_memset8_t     g_real_memset_d8;
static fn_memset16_t    g_real_memset_d16;
static fn_memset32_t    g_real_memset_d32;
static fn_graphlaunch_t g_real_graph_launch;
/* holder pid the C drain-watcher thread acked to; blocks submissions even
 * while the Python main thread sits in a CPU phase (paper SS4.2: the
 * driver blocks submissions; it does not wait for phase-boundary acks).
 * 0 = no local block. */
static volatile int64_t g_local_block = 0;

/* forward decls (definitions in the gate section below) */
static CUresult gated_cuLaunchKernel(CUfunction, unsigned, unsigned,
                                     unsigned, unsigned, unsigned, unsigned,
                                     unsigned, CUstream, void**, void**);
static CUresult gated_cuLaunchKernelEx(const void*, CUfunction, void**,
                                       void**);
static CUresult gated_cuMemcpyAsync(CUdeviceptr, CUdeviceptr, size_t,
                                    CUstream);
static CUresult gated_cuMemcpyDtoDAsync_v2(CUdeviceptr, CUdeviceptr, size_t,
                                           CUstream);
static CUresult gated_cuMemcpyDtoHAsync_v2(void*, CUdeviceptr, size_t,
                                           CUstream);
static CUresult gated_cuMemcpyHtoDAsync_v2(CUdeviceptr, const void*, size_t,
                                           CUstream);
static CUresult gated_cuMemsetD8Async(CUdeviceptr, unsigned char, size_t,
                                      CUstream);
static CUresult gated_cuMemsetD16Async(CUdeviceptr, unsigned short, size_t,
                                       CUstream);
static CUresult gated_cuMemsetD32Async(CUdeviceptr, unsigned int, size_t,
                                       CUstream);
static CUresult gated_cuGraphLaunch(CUgraphExec, CUstream);
static void *drain_watch_loop(void *arg);

/* --------------------------------------------------- real function ptrs */
typedef CUresult (*fn_cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned,
                                      unsigned, unsigned, unsigned,
                                      unsigned, CUstream, void**, void**);
typedef CUresult (*fn_cuMemcpyAsync)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
typedef CUresult (*fn_cuMemcpyDtoHAsync)(void*, CUdeviceptr, size_t, CUstream);
typedef CUresult (*fn_cuMemcpyHtoDAsync)(CUdeviceptr, const void*, size_t, CUstream);
typedef CUresult (*fn_cuCtxSynchronize)(void);
typedef CUresult (*fn_cuStreamSynchronize)(CUstream);
typedef CUresult (*fn_cuEventRecord)(CUevent, CUstream);
typedef CUresult (*fn_cuEventElapsedTime)(float*, CUevent, CUevent);
typedef CUresult (*fn_cuEventSynchronize)(CUevent);

static fn_cuLaunchKernel       real_cuLaunchKernel;
static fn_cuMemcpyAsync        real_cuMemcpyAsync;
static fn_cuMemcpyDtoHAsync    real_cuMemcpyDtoHAsync;
static fn_cuMemcpyHtoDAsync    real_cuMemcpyHtoDAsync;
static fn_cuCtxSynchronize     real_cuCtxSynchronize;
static fn_cuStreamSynchronize  real_cuStreamSynchronize;
static fn_cuEventRecord        real_cuEventRecord;
static fn_cuEventElapsedTime   real_cuEventElapsedTime;
static fn_cuEventSynchronize   real_cuEventSynchronize;

/* ------------------------------------------------------ shm ring (C) */
/* Fixed-layout SPSC ring, compatible with shmring.py's naming but with
 * a simpler binary layout for zero-copy C access.
 * Layout: [head:u64][pad:56B][tail:u64][pad:56B][slots...]
 * Each slot: [len:u32][pad:4B][data:len bytes]  SLOT_SIZE=8192 total.
 */
#define RING_HEADER   128
#define SLOT_SIZE     8192
#define NSLOTS        16
#define SHM_TOTAL     (RING_HEADER + NSLOTS * SLOT_SIZE)
#define SPIN_NS       200000ULL   /* 200us spin before park */
#define PARK_US       500

struct shim_ring {
    volatile uint64_t *head;
    volatile uint64_t *tail;
    uint8_t *slots;
    int fd;
    void *base;
};

static struct shim_ring g_req;   /* client → host requests  */
static struct shim_ring g_rsp;   /* host → client responses */

static int ring_open(struct shim_ring *r, const char *name, int create) {
    int flags = create ? (O_CREAT | O_RDWR) : O_RDWR;
    r->fd = shm_open(name, flags, 0666);
    if (r->fd < 0) return -1;
    if (create && ftruncate(r->fd, SHM_TOTAL) < 0) { close(r->fd); return -1; }
    r->base = mmap(NULL, SHM_TOTAL, PROT_READ | PROT_WRITE, MAP_SHARED, r->fd, 0);
    if (r->base == MAP_FAILED) { close(r->fd); return -1; }
    if (create) memset(r->base, 0, SHM_TOTAL);
    r->head = (volatile uint64_t *)r->base;
    r->tail = (volatile uint64_t *)((uint8_t *)r->base + 64);
    r->slots = (uint8_t *)r->base + RING_HEADER;
    return 0;
}

static void ring_close(struct shim_ring *r, int unlink_it) {
    if (r->base && r->base != MAP_FAILED) munmap(r->base, SHM_TOTAL);
    if (r->fd >= 0) close(r->fd);
    if (unlink_it) shm_unlink(g_ring_name);  /* only req ring unlinks */
}

static int ring_send(struct shim_ring *r, const void *data, uint32_t len) {
    if (len + 8 > SLOT_SIZE) return -1;
    uint64_t t = *r->tail;
    uint8_t *slot = r->slots + (t % NSLOTS) * SLOT_SIZE;
    /* wait for slot to be free (len==0) */
    struct timespec ts_start;
    clock_gettime(CLOCK_MONOTONIC, &ts_start);
    while (*(volatile uint32_t *)slot != 0) {
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        uint64_t elapsed_ns = (now.tv_sec - ts_start.tv_sec) * 1000000000ULL
                            + (now.tv_nsec - ts_start.tv_nsec);
        if (elapsed_ns < SPIN_NS) continue;
        usleep(PARK_US);
    }
    *(uint32_t *)(slot + 8) = 0;  /* clear first, then write data */
    memcpy(slot + 8, data, len);
    __sync_synchronize();          /* release: data visible before len */
    *(volatile uint32_t *)slot = len;
    __sync_synchronize();
    *r->tail = t + 1;
    return 0;
}

static int ring_recv(struct shim_ring *r, void *buf, uint32_t maxlen,
                     uint32_t *out_len, int timeout_ms) {
    uint64_t h = *r->head;
    uint8_t *slot = r->slots + (h % NSLOTS) * SLOT_SIZE;
    struct timespec ts_start;
    clock_gettime(CLOCK_MONOTONIC, &ts_start);
    while (1) {
        uint32_t n = *(volatile uint32_t *)slot;
        if (n) {
            if (n > maxlen) n = maxlen;
            memcpy(buf, slot + 8, n);
            __sync_synchronize();
            *(volatile uint32_t *)slot = 0;  /* free slot */
            __sync_synchronize();
            *r->head = h + 1;
            *out_len = n;
            return 0;
        }
        if (timeout_ms >= 0) {
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            int64_t elapsed_ms = (now.tv_sec - ts_start.tv_sec) * 1000
                               + (now.tv_nsec - ts_start.tv_nsec) / 1000000;
            if (elapsed_ms >= timeout_ms) return -1;
        }
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        uint64_t elapsed_ns = (now.tv_sec - ts_start.tv_sec) * 1000000000ULL
                            + (now.tv_nsec - ts_start.tv_nsec);
        if (elapsed_ns < SPIN_NS) continue;
        usleep(PARK_US);
    }
}

/* ------------------------------------------- message types (wire fmt) */
enum msg_type {
    MSG_LAUNCH_KERNEL    = 1,
    MSG_MEMCPY_ASYNC     = 2,
    MSG_MEMCPY_D2H       = 3,
    MSG_MEMCPY_H2D       = 4,
    MSG_CTX_SYNC         = 5,
    MSG_STREAM_SYNC      = 6,
    MSG_EVENT_RECORD     = 7,
    MSG_EVENT_ELAPSED    = 8,
    MSG_EVENT_SYNC       = 9,
    MSG_RESULT           = 100,
};

/* Wire format for cuLaunchKernel:
 * [type:u8][gridXYZ:3×u32][blockXYZ:3×u32][sharedMem:u32][stream:u64]
 * [numParams:u32][paramDataLen:u32][funcPtr:u64]
 * [paramData: paramDataLen bytes]
 * Stream and funcPtr are opaque handles; the host uses them as-is since
 * both processes share the same CUDA context (ctxproc created it).
 */
#pragma pack(push, 1)
struct launch_msg {
    uint8_t  type;           /* MSG_LAUNCH_KERNEL */
    uint32_t gridX, gridY, gridZ;
    uint32_t blockX, blockY, blockZ;
    uint32_t sharedMem;
    uint64_t stream;
    uint32_t numParams;
    uint32_t paramDataLen;
    uint64_t funcPtr;
    /* followed by paramDataLen bytes of packed parameter data */
};

struct memcpy_msg {
    uint8_t  type;           /* MSG_MEMCPY_* */
    uint64_t dst;
    uint64_t src;
    uint64_t size;
    uint64_t stream;
};

struct sync_msg {
    uint8_t  type;           /* MSG_CTX_SYNC / MSG_STREAM_SYNC / MSG_EVENT_SYNC */
    uint64_t handle;         /* stream or event */
};

struct event_elapsed_msg {
    uint8_t  type;           /* MSG_EVENT_ELAPSED_TIME */
    uint64_t start_event;
    uint64_t end_event;
};

struct result_msg {
    uint8_t  type;           /* MSG_RESULT */
    uint32_t cu_result;      /* CUresult */
    float    elapsed_ms;     /* only valid for MSG_EVENT_ELAPSED_TIME */
};
#pragma pack(pop)

/* -------------------------------------------------- param packing */
/* cuLaunchKernel's kernelParams is an array of pointers, each pointing
 * to a parameter value on the caller's stack.  We don't know the sizes
 * at the shim level, so we serialize the POINTER VALUES themselves and
 * let the host re-resolve them.
 *
 * WAIT — this won't work cross-process because the pointers are in the
 * CLIENT's address space.  The host can't dereference them.
 *
 * Solution: we capture the raw bytes at each pointer location.  But we
 * don't know the parameter sizes... PyTorch/Triton kernels typically use
 * 4 or 8 byte params (int32, int64, float, device pointers).
 *
 * Pragmatic approach: scan the kernelParams array until NULL sentinel,
 * assume each param is 8 bytes (covers pointers, int64, double; int32
 * values are zero-extended which is fine for little-endian).  Copy 8
 * bytes per param into a flat buffer.
 *
 * This is a known limitation documented in report.md.  A production shim
 * would extract param metadata from the compiled cubin/fatbin.
 */
#define MAX_PARAMS 64
#define PARAM_SIZE 8

static int pack_params(void **params, uint8_t *buf, uint32_t *out_nparams,
                       uint32_t *out_datalen) {
    if (!params) { *out_nparams = 0; *out_datalen = 0; return 0; }
    uint32_t n = 0;
    while (params[n] != NULL && n < MAX_PARAMS) {
        memcpy(buf + n * PARAM_SIZE, params[n], PARAM_SIZE);
        n++;
    }
    *out_nparams = n;
    *out_datalen = n * PARAM_SIZE;
    return 0;
}

/* On the host side, reconstruct kernelParams from packed data.
 * The reconstructed array points into a persistent buffer. */
static void *g_param_buf = NULL;
static void **g_param_ptrs = NULL;

static void ensure_param_buf(void) {
    if (!g_param_buf) {
        g_param_buf = malloc(MAX_PARAMS * PARAM_SIZE);
        g_param_ptrs = malloc((MAX_PARAMS + 1) * sizeof(void *));
    }
}

static void unpack_params(const uint8_t *data, uint32_t nparams,
                          void ***out_params) {
    ensure_param_buf();
    memcpy(g_param_buf, data, nparams * PARAM_SIZE);
    for (uint32_t i = 0; i < nparams; i++)
        g_param_ptrs[i] = g_param_buf + i * PARAM_SIZE;
    g_param_ptrs[nparams] = NULL;
    *out_params = g_param_ptrs;
}

/* -------------------------------------------------------- hooks */
CUresult cuLaunchKernel(CUfunction f,
                        unsigned gx, unsigned gy, unsigned gz,
                        unsigned bx, unsigned by, unsigned bz,
                        unsigned smem, CUstream stream,
                        void **params, void **extra) {
    if (g_gate_mode)   /* local call-level blocking, no forwarding ring */
        return gated_cuLaunchKernel(f, gx, gy, gz, bx, by, bz, smem,
                                    stream, params, extra);
    if (g_bypass) return real_cuLaunchKernel(f, gx, gy, gz, bx, by, bz,
                                             smem, stream, params, extra);
    struct launch_msg hdr = {
        .type = MSG_LAUNCH_KERNEL,
        .gridX = gx, .gridY = gy, .gridZ = gz,
        .blockX = bx, .blockY = by, .blockZ = bz,
        .sharedMem = smem,
        .stream = (uint64_t)(uintptr_t)stream,
        .funcPtr = (uint64_t)(uintptr_t)f,
    };
    uint8_t pbuf[MAX_PARAMS * PARAM_SIZE];
    uint32_t np, pdlen;
    pack_params(params, pbuf, &np, &pdlen);
    hdr.numParams = np;
    hdr.paramDataLen = pdlen;

    uint8_t wire[sizeof(hdr) + MAX_PARAMS * PARAM_SIZE];
    memcpy(wire, &hdr, sizeof(hdr));
    memcpy(wire + sizeof(hdr), pbuf, pdlen);
    uint32_t wlen = sizeof(hdr) + pdlen;

    if (ring_send(&g_req, wire, wlen) < 0) {
        fprintf(stderr, "[shim] ring_send failed for cuLaunchKernel\n");
        return CUDA_ERROR_UNKNOWN;
    }
    struct result_msg res;
    uint32_t rlen;
    if (ring_recv(&g_rsp, &res, sizeof(res), &rlen, 30000) < 0) {
        fprintf(stderr, "[shim] ring_recv timeout for cuLaunchKernel\n");
        return CUDA_ERROR_UNKNOWN;
    }
    return (CUresult)res.cu_result;
}

CUresult cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src, size_t n,
                       CUstream stream) {
    if (g_gate_mode) return gated_cuMemcpyAsync(dst, src, n, stream);
    if (g_bypass) return real_cuMemcpyAsync(dst, src, n, stream);
    struct memcpy_msg m = {.type = MSG_MEMCPY_ASYNC,
                           .dst = dst, .src = src, .size = n,
                           .stream = (uint64_t)(uintptr_t)stream};
    ring_send(&g_req, &m, sizeof(m));
    struct result_msg res; uint32_t rlen;
    ring_recv(&g_rsp, &res, sizeof(res), &rlen, 30000);
    return (CUresult)res.cu_result;
}

CUresult cuMemcpyDtoHAsync_v2(void *dst, CUdeviceptr src, size_t n,
                              CUstream stream) {
    if (g_gate_mode) return gated_cuMemcpyDtoHAsync_v2(dst, src, n, stream);
    if (g_bypass) return real_cuMemcpyDtoHAsync(dst, src, n, stream);
    struct memcpy_msg m = {.type = MSG_MEMCPY_D2H,
                           .dst = (uint64_t)(uintptr_t)dst, .src = src,
                           .size = n, .stream = (uint64_t)(uintptr_t)stream};
    ring_send(&g_req, &m, sizeof(m));
    struct result_msg res; uint32_t rlen;
    ring_recv(&g_rsp, &res, sizeof(res), &rlen, 30000);
    return (CUresult)res.cu_result;
}

CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr dst, const void *src, size_t n,
                              CUstream stream) {
    if (g_gate_mode) return gated_cuMemcpyHtoDAsync_v2(dst, src, n, stream);
    if (g_bypass) return real_cuMemcpyHtoDAsync(dst, src, n, stream);
    struct memcpy_msg m = {.type = MSG_MEMCPY_H2D,
                           .dst = dst, .src = (uint64_t)(uintptr_t)src,
                           .size = n, .stream = (uint64_t)(uintptr_t)stream};
    ring_send(&g_req, &m, sizeof(m));
    struct result_msg res; uint32_t rlen;
    ring_recv(&g_rsp, &res, sizeof(res), &rlen, 30000);
    return (CUresult)res.cu_result;
}

CUresult cuCtxSynchronize(void) {
    if (g_bypass) return real_cuCtxSynchronize();
    struct sync_msg m = {.type = MSG_CTX_SYNC, .handle = 0};
    ring_send(&g_req, &m, sizeof(m));
    struct result_msg res; uint32_t rlen;
    ring_recv(&g_rsp, &res, sizeof(res), &rlen, 30000);
    return (CUresult)res.cu_result;
}

CUresult cuStreamSynchronize(CUstream stream) {
    if (g_bypass) return real_cuStreamSynchronize(stream);
    struct sync_msg m = {.type = MSG_STREAM_SYNC,
                         .handle = (uint64_t)(uintptr_t)stream};
    ring_send(&g_req, &m, sizeof(m));
    struct result_msg res; uint32_t rlen;
    ring_recv(&g_rsp, &res, sizeof(res), &rlen, 30000);
    return (CUresult)res.cu_result;
}

CUresult cuEventRecord(CUevent event, CUstream stream) {
    if (g_bypass) return real_cuEventRecord(event, stream);
    struct event_elapsed_msg em = {.type = MSG_EVENT_RECORD,
                                   .start_event = (uint64_t)(uintptr_t)event,
                                   .end_event = (uint64_t)(uintptr_t)stream};
    ring_send(&g_req, &em, sizeof(em));
    struct result_msg res; uint32_t rlen;
    ring_recv(&g_rsp, &res, sizeof(res), &rlen, 30000);
    return (CUresult)res.cu_result;
}

CUresult cuEventElapsedTime(float *ms, CUevent start, CUevent end) {
    if (g_bypass) return real_cuEventElapsedTime(ms, start, end);
    struct event_elapsed_msg m = {.type = MSG_EVENT_ELAPSED,
                                  .start_event = (uint64_t)(uintptr_t)start,
                                  .end_event = (uint64_t)(uintptr_t)end};
    ring_send(&g_req, &m, sizeof(m));
    struct result_msg res; uint32_t rlen;
    ring_recv(&g_rsp, &res, sizeof(res), &rlen, 30000);
    if (ms) *ms = res.elapsed_ms;
    return (CUresult)res.cu_result;
}

CUresult cuEventSynchronize(CUevent event) {
    if (g_bypass) return real_cuEventSynchronize(event);
    struct sync_msg m = {.type = MSG_EVENT_SYNC,
                         .handle = (uint64_t)(uintptr_t)event};
    ring_send(&g_req, &m, sizeof(m));
    struct result_msg res; uint32_t rlen;
    ring_recv(&g_rsp, &res, sizeof(res), &rlen, 30000);
    return (CUresult)res.cu_result;
}

/* -------------------------------------------------- gate-mode blocking */
/* Resolve a real driver function from the private libcuda handle cudart
 * used (cached in the dlsym hook).  RTLD_NEXT cannot see RTLD_LOCAL libs. */
typedef void *(*fn_dlsym_t)(void *, const char *);
static fn_dlsym_t real_dlsym = NULL;

static void *gate_resolve(const char *name) {
    if (g_cuda_handle && real_dlsym)
        return real_dlsym(g_cuda_handle, name);
    return NULL;
}

/* Called at every interposed submission.  Fast path: no holder (and no
 * watcher-local block), or I am the holder -> return immediately (a single
 * volatile load).  Otherwise drain my in-flight GPU work, ack the holder,
 * and block at CALL granularity until the holder releases (or dies).
 * Re-checks after each release so a back-to-back new holder is honored.
 * v5: g_local_block lets the C drain-watcher's ack also hold the Python
 * main thread, which may never reach another launch call while the holder
 * sits in its timed region (it is deep in a CPU phase). */
static void gate_check(void) {
    if (!g_gate_mode || !g_gate_holder) return;
    for (;;) {
        int64_t h = *g_gate_holder;
        if (h == (int64_t)g_mypid) return;   /* I am the holder: never self-block */
        if (h == 0) {
            int64_t lb = g_local_block;
            if (lb == 0 || lb == (int64_t)g_mypid) return;   /* fast path */
            h = lb;
        }
        __sync_fetch_and_add(&g_n_blocked, 1);
        /* drain my own in-flight work so the holder sees an idle GPU */
        if (!g_real_ctxsync)
            g_real_ctxsync = (fn_ctxsync_t)gate_resolve("cuCtxSynchronize");
        if (g_real_ctxsync) g_real_ctxsync();
        /* ack once per holder epoch (file keyed by holder pid) */
        char ackpath[512];
        snprintf(ackpath, sizeof ackpath, "%s/drain.ack.%d.%lld",
                 g_run_dir, (int)g_mypid, (long long)h);
        if (access(ackpath, F_OK) != 0) {
            FILE *f = fopen(ackpath, "w");
            if (f) { fputs("idle", f); fclose(f); }
        }
        /* block until THIS holder releases / dies / run stops */
        struct timespec ts_start;
        clock_gettime(CLOCK_MONOTONIC, &ts_start);
        while (*g_gate_holder == h || g_local_block == h) {
            char pp[64];
            snprintf(pp, sizeof pp, "/proc/%lld", (long long)h);
            if (access(pp, F_OK) != 0) break;          /* holder died */
            if (g_run_dir[0]) {
                char stop[512];
                snprintf(stop, sizeof stop, "%s/STOP", g_run_dir);
                if (access(stop, F_OK) == 0) break;    /* run shutting down */
            }
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            uint64_t elapsed_ns = (now.tv_sec - ts_start.tv_sec) * 1000000000ULL
                                + (now.tv_nsec - ts_start.tv_nsec);
            if (elapsed_ns < g_gate_spin_ns) continue;
            usleep((useconds_t)g_gate_park_us);
        }
        /* loop: re-check in case a new holder took the gate immediately */
    }
}

static CUresult gated_cuLaunchKernel(CUfunction f,
                                     unsigned gx, unsigned gy, unsigned gz,
                                     unsigned bx, unsigned by, unsigned bz,
                                     unsigned smem, CUstream stream,
                                     void **params, void **extra) {
    __sync_fetch_and_add(&g_n_gated, 1);
    gate_check();
    if (!g_real_launch)
        g_real_launch = (fn_launch_t)gate_resolve("cuLaunchKernel");
    if (!g_real_launch) return CUDA_ERROR_UNKNOWN;
    return g_real_launch(f, gx, gy, gz, bx, by, bz, smem, stream, params, extra);
}

static CUresult gated_cuLaunchKernelEx(const void *config, CUfunction f,
                                       void **params, void **extra) {
    __sync_fetch_and_add(&g_n_gated, 1);
    gate_check();
    if (!g_real_launchex)
        g_real_launchex = (fn_launchex_t)gate_resolve("cuLaunchKernelEx");
    if (!g_real_launchex) return CUDA_ERROR_UNKNOWN;
    return g_real_launchex(config, f, params, extra);
}

/* ---- v5: gated interposers for the non-launch submission APIs ---- */
#define GATED_SUBMIT_BODY(sym, realvar, fnty, call)                       \
    gate_check();                                                         \
    if (!realvar)                                                         \
        realvar = (fnty)gate_resolve(sym);                                \
    if (!realvar) return CUDA_ERROR_UNKNOWN;                              \
    return realvar call;

static CUresult gated_cuMemcpyAsync(CUdeviceptr d, CUdeviceptr s, size_t n,
                                    CUstream st) {
    GATED_SUBMIT_BODY("cuMemcpyAsync", g_real_memcpy, fn_memcpy_t,
                      (d, s, n, st))
}
static CUresult gated_cuMemcpyDtoDAsync_v2(CUdeviceptr d, CUdeviceptr s,
                                           size_t n, CUstream st) {
    GATED_SUBMIT_BODY("cuMemcpyDtoDAsync_v2", g_real_memcpy_dtod,
                      fn_memcpy_t, (d, s, n, st))
}
static CUresult gated_cuMemcpyDtoHAsync_v2(void *d, CUdeviceptr s, size_t n,
                                           CUstream st) {
    GATED_SUBMIT_BODY("cuMemcpyDtoHAsync_v2", g_real_memcpy_dtoh,
                      fn_memcpy_d2h_t, (d, s, n, st))
}
static CUresult gated_cuMemcpyHtoDAsync_v2(CUdeviceptr d, const void *s,
                                           size_t n, CUstream st) {
    GATED_SUBMIT_BODY("cuMemcpyHtoDAsync_v2", g_real_memcpy_htod,
                      fn_memcpy_h2d_t, (d, s, n, st))
}
static CUresult gated_cuMemsetD8Async(CUdeviceptr d, unsigned char c,
                                       size_t n, CUstream st) {
    GATED_SUBMIT_BODY("cuMemsetD8Async", g_real_memset_d8, fn_memset8_t,
                      (d, c, n, st))
}
static CUresult gated_cuMemsetD16Async(CUdeviceptr d, unsigned short c,
                                        size_t n, CUstream st) {
    GATED_SUBMIT_BODY("cuMemsetD16Async", g_real_memset_d16, fn_memset16_t,
                      (d, c, n, st))
}
static CUresult gated_cuMemsetD32Async(CUdeviceptr d, unsigned int c,
                                        size_t n, CUstream st) {
    GATED_SUBMIT_BODY("cuMemsetD32Async", g_real_memset_d32, fn_memset32_t,
                      (d, c, n, st))
}
static CUresult gated_cuGraphLaunch(CUgraphExec gh, CUstream st) {
    GATED_SUBMIT_BODY("cuGraphLaunch", g_real_graph_launch, fn_graphlaunch_t,
                      (gh, st))
}

/* -------------------------------------------------- drain watcher (v5) */
/* Paper SS4.2 driver semantics: blocking submissions must not depend on
 * the tenant reaching a Python phase boundary.  A sibling deep in a CPU
 * phase (import/triton compile) never hits gate_check, so the holder used
 * to wait on its phase-boundary ack (drain p95 0.34-0.85s, tail 6.12s).
 * This GIL-free C thread sees the drain request within ~1ms, blocks the
 * process's submissions (g_local_block + the gate page the holder already
 * published), drains in-flight work and acks.  Double sync: a submission
 * that raced past gate_check microseconds before the block flag lands is
 * enqueued (and covered) by the second sync after a short gap.  The block
 * is held until the request file disappears (holder exit clears the gate
 * page BEFORE deleting the request, so the main thread resumes only after
 * the region truly ends). */
static long read_pid_file(const char *p) {
    FILE *f = fopen(p, "r");
    if (!f) return -1;
    long v = -1;
    if (fscanf(f, "%ld", &v) != 1) v = -1;
    fclose(f);
    return v;
}

static void *drain_watch_loop(void *arg) {
    (void)arg;
    char reqpath[512], stoppath[512], ackpath[512], pp[64];
    snprintf(reqpath, sizeof reqpath, "%s/drain.request", g_run_dir);
    snprintf(stoppath, sizeof stoppath, "%s/STOP", g_run_dir);
    int64_t acked = 0;
    for (;;) {
        long holder = read_pid_file(reqpath);
        int stop = access(stoppath, F_OK) == 0;
        if (holder > 0 && holder != (long)g_mypid && !stop) {
            g_local_block = holder;   /* track the live request every cycle */
            if (acked != holder) {
                snprintf(pp, sizeof pp, "/proc/%ld", holder);
                if (access(pp, F_OK) == 0) {
                    if (!g_real_ctxsync)
                        g_real_ctxsync =
                            (fn_ctxsync_t)gate_resolve("cuCtxSynchronize");
                    if (g_real_ctxsync) {
                        g_real_ctxsync();
                        usleep(2000);
                        g_real_ctxsync();
                    }
                    snprintf(ackpath, sizeof ackpath,
                             "%s/drain.ack.%d.%ld",
                             g_run_dir, (int)g_mypid, holder);
                    if (access(ackpath, F_OK) != 0) {
                        FILE *f = fopen(ackpath, "w");
                        if (f) { fputs("idle", f); fclose(f); }
                    }
                    __sync_fetch_and_add(&g_n_watched, 1);
                    acked = holder;
                }
            }
        } else {
            /* no request / I am the holder / shutting down: never self-block.
             * Clearing on holder==mypid is what stops a process that just
             * took the gate from blocking itself with a stale g_local_block
             * left from being a sibling under the previous holder. */
            g_local_block = 0;
            if (holder <= 0 || stop) acked = 0;
        }
        /* Adaptive cadence: the polling thread itself is CPU noise, and the
         * evalcore timing protocol syncs inside each event window, so a
         * 1ms wakeup lands in a sibling's/our own timed loop and inflates
         * measured GPU time.  Poll fast only while a drain request is
         * pending and I still must react to it; go long-sleep while I hold
         * the gate (in my timed region), while already acked (holder owns
         * the GPU, nothing to do), or when idle with no requester. */
        int quick = (holder > 0 && holder != (long)g_mypid && !stop &&
                     acked != holder);
        usleep(quick ? 1000 : 20000);
    }
    return NULL;
}

/* ---- dlsym interposition ----
 * cudart/triton dlopen libcuda with RTLD_LOCAL and resolve symbols via
 * dlsym on that private handle, bypassing LD_PRELOAD PLT interposition.
 * We interpose dlsym itself and hand back our gated launch pointers, while
 * caching the REAL function (resolved from the caller's handle) so the
 * gated wrapper can still execute locally. */
static volatile int g_in_dlsym = 0;
void *dlsym(void *handle, const char *symbol) {
    if (!real_dlsym) {
        if (__sync_bool_compare_and_swap(&g_in_dlsym, 0, 1)) {
            real_dlsym = (fn_dlsym_t)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
            if (!real_dlsym)
                real_dlsym = (fn_dlsym_t)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34");
            g_in_dlsym = 0;
        }
        if (!real_dlsym) {
            void *r2 = dlvsym(handle, symbol, "GLIBC_2.2.5");
            if (!r2) r2 = dlvsym(handle, symbol, "GLIBC_2.34");
            return r2;
        }
    }
    void *r = real_dlsym(handle, symbol);
    if (g_gate_mode && symbol) {
        if (strncmp(symbol, "cu", 2) == 0) g_cuda_handle = handle;
        if (strcmp(symbol, "cuLaunchKernel") == 0) {
            if (r) g_real_launch = (fn_launch_t)r;
            return (void *)gated_cuLaunchKernel;
        }
        if (strcmp(symbol, "cuLaunchKernelEx") == 0) {
            if (r) g_real_launchex = (fn_launchex_t)r;
            return (void *)gated_cuLaunchKernelEx;
        }
        /* v5: remaining submission APIs (see coverage note above); the
         * memcpy/memset/graph interposers are gated behind an ablation
         * switch so we can attribute their timing impact. */
        if (!g_no_submithook) {
        if (strcmp(symbol, "cuMemcpyAsync") == 0) {
            if (r) g_real_memcpy = (fn_memcpy_t)r;
            return (void *)gated_cuMemcpyAsync;
        }
        if (strcmp(symbol, "cuMemcpyDtoDAsync_v2") == 0) {
            if (r) g_real_memcpy_dtod = (fn_memcpy_t)r;
            return (void *)gated_cuMemcpyDtoDAsync_v2;
        }
        if (strcmp(symbol, "cuMemcpyDtoHAsync_v2") == 0) {
            if (r) g_real_memcpy_dtoh = (fn_memcpy_d2h_t)r;
            return (void *)gated_cuMemcpyDtoHAsync_v2;
        }
        if (strcmp(symbol, "cuMemcpyHtoDAsync_v2") == 0) {
            if (r) g_real_memcpy_htod = (fn_memcpy_h2d_t)r;
            return (void *)gated_cuMemcpyHtoDAsync_v2;
        }
        if (strcmp(symbol, "cuMemsetD8Async") == 0) {
            if (r) g_real_memset_d8 = (fn_memset8_t)r;
            return (void *)gated_cuMemsetD8Async;
        }
        if (strcmp(symbol, "cuMemsetD16Async") == 0) {
            if (r) g_real_memset_d16 = (fn_memset16_t)r;
            return (void *)gated_cuMemsetD16Async;
        }
        if (strcmp(symbol, "cuMemsetD32Async") == 0) {
            if (r) g_real_memset_d32 = (fn_memset32_t)r;
            return (void *)gated_cuMemsetD32Async;
        }
        if (strcmp(symbol, "cuGraphLaunch") == 0) {
            if (r) g_real_graph_launch = (fn_graphlaunch_t)r;
            return (void *)gated_cuGraphLaunch;
        }
        }
        if (strcmp(symbol, "cuCtxSynchronize") == 0) {
            if (r) g_real_ctxsync = (fn_ctxsync_t)r;
        }
    }
    return r;
}

/* -------------------------------------------------- constructor */
__attribute__((constructor))
static void shim_init(void) {
    /* resolve real functions BEFORE anything else */
    real_cuLaunchKernel      = dlsym(RTLD_NEXT, "cuLaunchKernel");
    real_cuMemcpyAsync       = dlsym(RTLD_NEXT, "cuMemcpyAsync");
    real_cuMemcpyDtoHAsync   = dlsym(RTLD_NEXT, "cuMemcpyDtoHAsync_v2");
    real_cuMemcpyHtoDAsync   = dlsym(RTLD_NEXT, "cuMemcpyHtoDAsync_v2");
    real_cuCtxSynchronize    = dlsym(RTLD_NEXT, "cuCtxSynchronize");
    real_cuStreamSynchronize = dlsym(RTLD_NEXT, "cuStreamSynchronize");
    real_cuEventRecord       = dlsym(RTLD_NEXT, "cuEventRecord");
    real_cuEventElapsedTime  = dlsym(RTLD_NEXT, "cuEventElapsedTime");
    real_cuEventSynchronize  = dlsym(RTLD_NEXT, "cuEventSynchronize");

    if (getenv("KREX_SHIM_BYPASS")) { g_bypass = 1; return; }
    if (getenv("KREX_SHIM_VERBOSE")) g_verbose = 1;
    g_mypid = getpid();

    /* gate mode takes precedence: map the shared holder page, no rings */
    const char *gs = getenv("KREX_GATE_SHM");
    if (gs && *gs) {
        const char *sp = getenv("KREX_GATE_SPIN_NS");
        if (sp && *sp) g_gate_spin_ns = strtoull(sp, NULL, 10);
        const char *pk = getenv("KREX_GATE_PARK_US");
        if (pk && *pk) g_gate_park_us = strtoull(pk, NULL, 10);
        if (getenv("KREX_SHIM_WATCHER")) g_enable_watcher = 1;
        if (getenv("KREX_SHIM_NO_SUBMITHOOK")) g_no_submithook = 1;
        const char *rd = getenv("KREX_RUN_DIR");
        if (rd) snprintf(g_run_dir, sizeof g_run_dir, "%s", rd);
        char pname[160];
        snprintf(pname, sizeof pname, "/%s", gs);
        int fd = shm_open(pname, O_RDWR, 0666);
        if (fd >= 0) {
            void *base = mmap(NULL, 4096, PROT_READ | PROT_WRITE,
                              MAP_SHARED, fd, 0);
            close(fd);
            if (base != MAP_FAILED) {
                g_gate_base = base;
                g_gate_holder = (volatile int64_t *)base;
                g_gate_mode = 1;
                pthread_t wth;
                if (g_enable_watcher &&
                    pthread_create(&wth, NULL, drain_watch_loop, NULL) == 0)
                    pthread_detach(wth);
                else if (g_enable_watcher)
                    fprintf(stderr, "[shim] drain watcher thread failed to "
                                    "start; falling back to call-boundary "
                                    "acks only\n");
                if (g_verbose)
                    fprintf(stderr, "[shim] gate mode active pid=%d page=%s\n",
                            (int)g_mypid, gs);
                return;
            }
        }
        fprintf(stderr, "[shim] gate page '%s' unavailable; bypassing\n", gs);
        g_bypass = 1;
        return;
    }

    const char *rn = getenv("KREX_SHIM_RING");
    if (!rn || !*rn) {
        fprintf(stderr, "[shim] KREX_SHIM_RING not set; bypassing\n");
        g_bypass = 1;
        return;
    }
    snprintf(g_ring_name, sizeof(g_ring_name), "%s", rn);

    /* open rings (client attaches; ctxproc creates) */
    char req_name[140], rsp_name[140];
    snprintf(req_name, sizeof(req_name), "%s_req", g_ring_name);
    snprintf(rsp_name, sizeof(rsp_name), "%s_rsp", g_ring_name);

    if (ring_open(&g_req, req_name, 0) < 0) {
        fprintf(stderr, "[shim] cannot open req ring '%s': %s; bypassing\n",
                req_name, strerror(errno));
        g_bypass = 1;
        return;
    }
    if (ring_open(&g_rsp, rsp_name, 0) < 0) {
        fprintf(stderr, "[shim] cannot open rsp ring '%s': %s; bypassing\n",
                rsp_name, strerror(errno));
        g_bypass = 1;
        return;
    }
    if (g_verbose)
        fprintf(stderr, "[shim] active, ring=%s pid=%d\n", g_ring_name, getpid());
}

__attribute__((destructor))
static void shim_fini(void) {
    if (g_gate_mode) {
        fprintf(stderr, "[shim] gate pid=%d interposed_submits=%ld "
                        "blocked=%ld watcher_acks=%ld\n",
                (int)g_mypid, g_n_gated, g_n_blocked, g_n_watched);
        if (g_gate_base && g_gate_base != MAP_FAILED) munmap(g_gate_base, 4096);
    }
    if (!g_bypass) {
        ring_close(&g_req, 0);
        ring_close(&g_rsp, 0);
    }
    free(g_param_buf);
    free(g_param_ptrs);
}