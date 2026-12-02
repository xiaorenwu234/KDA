# KREX 论文复现报告（单卡 RTX 5090，v2 对齐版）

**论文**: KREX: Concurrent Kernel Benchmarking on Shared GPUs via Region-Granular
Exclusivity (arXiv:2609.30057v1, Feng et al., HKUST + Alibaba, 2026-09)

**复现日期**: 2026-11-25 · **硬件**: 1× NVIDIA RTX 5090 (32GB, 170 SM, L2 100.7MB)
+ AMD Ryzen 9 9950X (16 核 32 线程) · **软件**: PyTorch 2.11.0+cu130, Python 3.12
(toolsafe env) · 无 root（不能锁频）

**v2 相对 v1 的对齐升级**：共享内存环形 RPC（异步提交 + spin-park 等待）、
CPU 切片约束与预留核独占、保温进程钉住显存时钟且测量窗静默、ctxproc
退役替换恢复、更细 drain 检查点、命令流扩到 132 命令 + 30 排名对、
三模式全 K∈{1,2,4,8} 扫描、新增 Fig.2c/Fig.10b/Fig.12 对应实验与图表。
v1 产物保留在 `runs/main/`，v2 在 `runs/main2/`。

**v4 升级（2026-11-26）**：调用级 gate shim 落地（`--mode shim`）——
LD_PRELOAD 进 ctxproc，dlsym hook 拦截 cuLaunchKernel/cuLaunchKernelEx，
经 shm gate 页查 holder，非 holder 在**调用粒度**排空+ack+阻塞，替代
相位级协作 drain（消除最后一个设计语义近似）。产物在 `runs/shim_*`，
跨 root 对比见 `compare_shim.py` / `runs/shim_compare.json`。

**v5 升级（2026-12-02）**：把 §4 差距清单中可代码修复的对齐项全部落地——
① **提交 API 全覆盖**：gate shim 从只拦 launch 扩到 cuMemcpy*/
cuMemsetD*/cuGraphLaunch（dlsym hook + 导出 PLT 双路），兄弟无法再靠
非 launch 提交绕过独占；实测仅此一项即把 drain 尾部 6.12→0.96s、吞吐
+23%，P 零回归（`runs/v5_shim_K4_final`）。② **进程树冻结**：`region.py`
改 `sig_tree()`（killpg 整组）+ `ctxproc.py` 启动 `os.setpgrp()`，冻结
覆盖 ninja/ptxas 编译子进程（v4 只 SIGSTOP 裸 pid，子进程漏冻结）。
③ **C drain-watcher 线程**：GIL-free pthread 轮询 drain.request，让深处
CPU 相的兄弟也能毫秒级 drain+ack——但实测在线程会给同驻计时循环引入
调度/driver 抖动（P 6.4%→36%），故 **默认关闭、`KREX_SHIM_WATCHER=1`
opt-in**（诚实结论：共享非 MPS GPU 上，以保真换吞吐不划算）。④ **显存
感知准入**：`run_krex.py --admission` 落地论文 §4.3 共享预算 + backfill
first-fit（demand 口径同 `motivation/sim_mem.py`），替代静态 0.85/K 配额
与选流期 2.5GB 排除；krex K8 --admission 0 OOM。产物 `runs/v5_*`。

---

## 1. 论文核心论断与复现范围

论文提出 **区域粒度独占 (E3)**：kernel 评测命令中只有计时循环需要独占 GPU，
其余阶段（import、编译、建权重、正确性检查）可并发。两个机制：

1. **区域内独占**（§4.2）：gate 锁 → 阻塞兄弟 GPU 提交 → drain 在途工作
   → 等 ack → SIGSTOP 冻结兄弟进程树 → 提交线程绑预留核 → L2 flush → 计时；
   退出顺序 sync→解冻→unpin→cleanup→开 gate（不可反）。
2. **区域外并发**（§4.3）：常驻上下文进程池复用 CUDA context；客户端经
   共享内存环形 RPC 转发 GPU 调用（最小 shm 传输、异步 fire-and-forget
   提交、spin-park 等待）；CPU 切片隔离 + 预留核；每命令清理与故障恢复。

论文结果（H20, 16 并发 + MPS）：吞吐 **3.4×** native，p95 计时膨胀
**P=2.5%**（ungated 154–495%）；区域占命令时长中位 **12%**。

### 设计对齐表（v2）

| 论文机制 | 复现实现 | 文件 |
|---|---|---|
| `region.critical()` 一行标记 API | `RegionRuntime.critical()` 上下文管理器 | `region.py` |
| gate + drain + ack 协议 | flock 排他锁 + drain.request/ack 文件协议 | `region.py` |
| entry epoch 绑定 | ack 以 holder pid 为 epoch 键（防连续 holder 竞态） | `region.py` |
| 冻结兄弟进程树 | SIGSTOP/SIGCONT；v5 起 `sig_tree()` killpg 整组（ctxproc `setpgrp` 成组领导，覆盖 ninja/ptxas 子进程），非组领导回退单 pid | `region.py`, `ctxproc.py` |
| 先解冻再开 gate 的退出顺序 | exit(): sync→SIGCONT→unpin→cleanup→unlock | `region.py` |
| holder 死亡恢复 | dispatcher 看门狗 `recover()` | `region.py`, `run_krex.py` |
| **CPU 切片隔离**（§4.2） | 租户（ctxproc/client/warmer）启动即限在 slice=核 0–13+HT；预留核 14/15/30/31 平时空闲、区域期独占领 | `ctxproc.py`, `client.py`, `warmer.py` |
| **提交线程绑预留核** | 区域进入时 `sched_setaffinity` 到预留核，退出恢复 slice | `region.py` |
| **最小 shm 传输**（§4.3-1） | SPSC 共享内存环形缓冲（固定槽位、无每调用分配），req/rsp 双环 | `shmring.py` |
| **异步转发**（§4.3-2） | `send()` 单向 fire-and-forget，提交即返回不等回复 | `shmring.py`, `client.py` |
| **spin-park 等待**（§4.3-3） | `recv()` 先自旋 200µs 再停放（sleep 代替 futex） | `shmring.py` |
| 常驻上下文进程池 | K 个长命 ctxproc，context 只建一次（池启动 1.0–1.5s） | `ctxproc.py` |
| 客户端/上下文进程分离 | client 不 import torch、无 CUDA context、可独立退出 | `client.py` |
| **每命令清理 + 故障恢复** | empty_cache+reset_peak；ctxproc 死亡退役替换（respawn≤2 次） | `ctxproc.py`, `run_krex.py` |
| 协作式 drain（CPU 相位 fallback） | 相位边界 + 正确性 ref/cand 之间 `poll_drain()`；等 gate 的 NB flock 循环内也响应 drain | `ctxproc.py`, `region.py` |
| **调用级提交阻塞**（§4.2 driver 级，v4） | shim 模式：dlsym hook cuLaunchKernel/Ex → gate shm 页 holder 检查 → 非 holder cuCtxSynchronize 排空 + ack + 阻塞至 holder 释放（快路径单次 volatile load） | `cuda_shim.c`, `gatepage.py`, `region.py` |
| **提交 API 全覆盖**（§4.2，v5） | gate 拦截从 launch 扩到 cuMemcpyAsync/DtoD/DtoH/HtoD、cuMemsetD8/16/32、cuGraphLaunch（dlsym hook + 导出 PLT 双路，真实函数缓存后透传） | `cuda_shim.c` |
| **CPU 相兄弟毫秒级 drain**（§4.2，v5，opt-in） | GIL-free C watcher 线程轮询 drain.request，先置 g_local_block 再双 cuCtxSynchronize 后 ack；因同驻计时抖动 P 6.4→36%，默认关闭 `KREX_SHIM_WATCHER=1` 开启 | `cuda_shim.c` |
| **显存感知准入**（§4.3，v5） | `--admission`：共享预算 0.85×VRAM + backfill first-fit（demand=冒烟实测峰值，缺失同 band 中位数填补），替代静态 0.85/K 配额 | `run_krex.py` |
| E2 native 基线 | 每命令全新进程，串行整命令租约 | `native_worker.py` |
| KREX-serial / gate-on-GPU / ungated | mode=krex K=1 / gate_gpu / ungated，全 K 扫描 | `run_krex.py` |
| Q1–Q4 + Fig.2c/6/8/9/10b/11/12 指标 | 见 §3 | `analyze.py`, `bench_ctxcreate.py`, `run_forwarding.py`, `plot.py` |

### 仍存在的偏差（诚实声明）

1. **单卡**（论文 16×H20 + 16×MI308X 四节点）→ 无跨 GPU 切片/NUMA 演示；
   CPU 切片为 28 线程（14 物理核），预留 2 物理核 + HT。
2. **转发粒度**：默认矩阵为相位级（整个 eval job 在 ctxproc 内执行）。
   v3 曾实现跨进程转发 shim，但实测**空转**（client 无 CUDA 调用、ctxproc
   未加载 shim）；v4 改为 gate 模式直接加载进 ctxproc，dlsym hook 拦截真实
   launch（实测每 ctx 6.7万–54.6万次拦截、52–66 次调用级阻塞），设计对齐
   Fig.5。控制面仍是 Python 而非论文 ~20k 行 C++，Fig.12 开销绝对值仍大
   一个量级（见 §3）。
3. **GPU 提交阻塞已对齐调用级 + 全提交 API**（v4 launch；v5 扩到
   copy/memset/graph，消除兄弟靠非 launch 提交漏进计时窗的残余通道）。
   CPU 相 drain 延迟也已由 v5 watcher 收窄至毫秒级（drain max 6.12→
   0.09s），但共享非 MPS GPU 上 watcher 线程同步染同驻计时（P 6.4→36%），
   故默认关闭；不开 watcher 时，仅提交全覆盖已把 drain max 压到 0.96s
   （见 §3 v5 表）。CPU 编译相不可被打断这一点仍与论文一致（论文靠
   进程树冻结兼容，v5 冻结已改整组）。
4. **无 AMD**（R4 异构性未复现）；**无 root 锁频**（用保温进程替代，见 §4）。
5. **命令流规模**：132 命令 + 30 对（论文回放 20k+）；选流期仍有
   2.5GB 排除遗留（历史 stream 已筛），v5 `--admission` 提供显存感知
   准入后新选流可不依赖该排除（motivation/ 仿真 + krex K8 --admission
   实测 0 OOM 验证）；K 最大 8（论文 16；K=16 已尝试，静态配额下
   OOM/超时崩溃，判定单卡不可对标，见 motivation/report.md）。
6. **MPS 可选**：主矩阵用普通时间共享，`krex_K4_mps` 单独对照。

---

## 2. 实验设置

- **命令流** (`runs/main2/stream.json`)：132 命令、30 排名对（记录差距
  0.95–1.08×）、21 个含 ≥3 候选的任务（用于 tau-b 轨迹分析）。从
  coloc/catalog.json（13973 真实 agent trace 候选）分层冒烟筛选，
  复用 v1 冒烟缓存。所有配置回放**同一流**。
- **计时协议**：严格 KernelBench 官方协议（`coloc/evalcore.py`）：
  warmup 3 → empty_cache → 每 trial sync→256MB L2 flush（≥本机 L2
  100.7MB，对应论文"L2-sized buffer"）→CUDA event 包单次 forward→sync，
  discard_first=1，20 trials，报 mean；正确性 atol=rtol=1e-2。
- **配置矩阵（15）**：native×2（run-to-run 对照）、krex/gate_gpu/ungated
  各 K=1/2/4/8（Fig.11 全扫描）、krex K=4+MPS。
- **显存配额**：每 ctxproc `min(0.25, 0.85/K)`。
- **时钟公平**：保温进程（512² matmul 每 2ms + 64MB 显存拷贝每 4ms，
  实测钉住 SM 2767MHz / 显存 13801MHz 满血）；**所有模式**的测量窗内
  保温静默（krex/gate_gpu 经 drain+冻结，native/ungated 经
  `WARM_PAUSE.<pid>` 文件）——保温只桥接命令间空闲间隙，不是租户。
- **保真度指标**（Eq.1）：r = t_mode / t_native1，P = p95(r) − 1；
  按 native 实测时长分档 <0.1 / 0.1–1 / 1–10 / ≥10ms。

## 3. 结果

### Q2 吞吐（论文 Fig.7 / Fig.11 左）

| 配置 | cmds/min | vs native | 配置 | cmds/min | vs native |
|---|---|---|---|---|---|
| native1 / native2 | 29.47 / 29.41 | 1.00× | ungated K=1 | 77.07 | 2.62× |
| krex K=1 (serial) | 75.44 | **2.56×** | ungated K=2 | 115.99 | 3.94× |
| krex K=2 | 96.59 | 3.28× | ungated K=4 | 138.88 | 4.71× |
| **krex K=4** | **104.64** | **3.55×** | ungated K=8 | 151.40 | 5.14× |
| krex K=8 | 97.20 | 3.30× | gate_gpu K=4 | 101.53 | 3.45× |
| krex K=4+MPS | 110.90 | 3.76× | gate_gpu K=8 | 102.93 | 3.49× |

- **头条论断复现**：KREX K4 = **3.55×** native（论文 3.4×）。
- context 复用单独 2.56×（论文 1.09×）：命令中位墙钟 1.22s（论文 10.2s），
  import 0.48s + ctx 创建 0.09s 的固定成本占比更大。
- K=8 回落：16 物理核上 8 ctxproc + 8 客户端过订阅（论文节点 8 卡分摊
  CPU，无此瓶颈）；gate_gpu 无冻结开销，K8 仍微升。
- ungated 吞吐更高（与论文 MI308X 一致；论文 H20 靠 MPS 反超）。
  本机 MPS 仅 +6% 且恶化尾部（见下）。

### Q3 计时保真（论文 Fig.8/9，P = p95(r)−1）

| 配置 | P(全部) | P(>1ms) | 中位 r | ±5% 内 |
|---|---|---|---|---|
| native2（对照） | 0.56% | 0.56% | 0.9998 | 99.2% |
| krex K=1 | 5.15% | 5.31% | 1.0011 | 73.8% |
| krex K=2 | 6.75% | 7.02% | 1.0030 | 79.5% |
| **krex K=4** | **6.20%** | **6.20%** | **1.0045** | **80.3%** |
| krex K=8 | 6.03% | 6.03% | 1.0076 | 87.1% |
| gate_gpu K=4 | 3.16% | 2.49% | 1.0077 | 87.7% |
| gate_gpu K=8 | 2.86% | 2.81% | 1.0091 | 92.4% |
| ungated K=1 | 1.32% | 1.33% | 1.0011 | 79.2% |
| ungated K=2 | 91.2% | 91.2% | 1.0110 | 46.6% |
| **ungated K=4** | **353%** | **269%** | 1.3551 | 33.6% |
| **ungated K=8** | **739%** | **594%** | 3.1662 | 33.3% |
| krex K=4+MPS | 9.30% | 10.1% | 1.0106 | 74.2% |

分档 P（krex K4）：<0.1ms 5.0% · 0.1–1ms 7.3% · 1–10ms **1.9%** ·
≥10ms 6.7%（论文 >0.1/>1/>10ms：3.90 / 1.58 / 0.30%）。
CDF 见 `figs/fig8_cdf.png`，分档箱线见 `figs/fig9_bands.png`。

- **核心对比复现**：无保护共享 P=91–594%（论文 154–495%），区域独占压回
  个位数；中位 r≈1.00、无系统性偏移（v1 的 DVFS 偏移已消除，见 §4）。
- P 绝对值（~6%）高于论文（~2.5%）：单卡所有并发命令挤同一 GPU，区域
  切换更频繁。v4 消融进一步表明：主因不是 drain 相位粒度，而是绑核与
  单卡切换成本（见下节）。
- **消融方向仍与论文相反**：gate_gpu（P=2.5%）优于完整 krex（6.2%）。
  论文 CPU 保护进一步降膨胀（4.63→2.45%）；v2 曾归因于 SIGSTOP/SIGCONT
  解冻风暴，但 v4 消融修正了这一归因：无冻结的 shim 同样在 ≥10ms 档
  中位 r≈1.045，去掉绑核后降到 1.0245——**膨胀主要来自绑预留核**（见下节）。
- **MPS 恶化尾部**：P(≥10ms) 6.7%→59.1%（两个 ~11.5ms level3 kernel
  膨胀 ~1.6×），尽管 drain+冻结完整执行。论文 H20 上 MPS 几乎无损
  （2.23→2.45%）——硬件/驱动差异，如实记录。

### 调用级 gate shim（v4，`--mode shim`，论文 §4.2 driver 级阻塞）

shim 加载进 ctxproc（真正提交 kernel 的进程），dlsym hook 拦截
cuLaunchKernel/cuLaunchKernelEx（torch 与 triton 两条路径均覆盖，探针
实测各 5/5）；非 holder 在每次 launch 处排空自身在途工作、写 ack、阻塞至
holder 释放。gate 页为 POSIX shm（holder_pid + epoch），快路径仅一次
volatile load；ack/holder 死亡检测/STOP 响应与既有协议完全复用。

| 配置（ref=native1） | cmds/min | P(全部) | P(>1ms) | 中位 r | ±5% 内 | drain p95/max (s) |
|---|---|---|---|---|---|---|
| krex K4（协作 drain） | 104.64 | 6.20% | 6.20% | 1.0045 | 80.3% | 1.20 / 4.29 |
| krex K8 | 97.20 | 6.03% | 6.03% | 1.0076 | 87.1% | 1.72 / 3.75 |
| shim K4（调用级，绑核） | 93.66 | 6.49% | 6.62% | 1.0002 | 80.3% | 0.85 / 6.12 |
| shim K8 | 117.59 | 7.81% | 7.81% | 1.0033 | 83.3% | 0.53 / 1.18 |
| shim_park K4（spin=0/park=2ms） | 115.41 | 7.60% | 7.83% | 1.0027 | 78.0% | 0.34 / 0.90 |
| shim_fz K4（+SIGSTOP 冻结） | 113.44 | 7.86% | 8.39% | 1.0038 | 81.7% | 0.36 / 0.94 |
| **shim_np K4（去绑核）** | **113.87** | **3.82%** | **4.42%** | 1.0049 | **90.9%** | 0.51 / 0.91 |
| shim_np K8 | 122.23 | 9.31% | 10.10% | 1.0061 | 88.6% | 0.50 / 1.23 |

（shim_park/fz/np 的 K8 变体同目录可查；完整分档/排名/tau-b 见
`runs/shim_compare.json`。所有 shim 变体 132/132 正确，仅 shim_fz_K4
131/132——已知 flaky 命令 2_14_s119。）

### v5：提交全覆盖 + 进程树冻结 + 显存准入（2026-12-02，`runs/v5_*`）

| 配置（ref=native1，同流 132） | 正确 | cmds/min | P(>1ms) | 中位 r | drain p95/max (s) |
|---|---|---|---|---|---|
| v4 shim K4（仅拦 launch） | 132/132 | 93.66 | 6.49% | 1.0002 | 0.78 / 6.12 |
| **v5 shim K4（全提交拦截，watcher 关）** | 132/132 | **115.30** | **6.43%** | 1.0157 | **0.31 / 0.96** |
| v5 shim K4（watcher opt-in） | 132/132 | 128.89 | 35.82% | 1.0284 | 0.03 / 0.09 |
| v5 krex K4（进程树冻结回归） | 131/132* | 101.59 | 6.00% | 1.0168 | 1.26 / 3.35 |
| v5 krex K8 --admission（预算 27715MB） | 131/132* | 99.35 | 6.28% | 1.0171 | 1.61 / 3.94 |

（* 失败均为 §4 已知 flaky 命令；准入统计：peak_inuse 10.2GB ≪ 预算，
0 OOM，53/132 demand 按同 band 中位数填补，gate max 25.96→11.02s。）

**v5 实测结论**：

1. **提交全覆盖是纯收益**：兄弟在 memcpy/memset 处也会命中 gate_check，
   更早排空+ack，drain 尾部 6.12→0.96s、吞吐 +23%，P 持平（6.43 vs
   6.49%）；中位 r 1.0002→1.0157，拦截包装的每调用开销（volatile load +
   分支 + 指针缓存）对短 kernel 计时有 ~1.5% 可测入量，如实记录。
2. **watcher 线程是保真/吞吐取舍，不是免费午餐**：毫秒级 drain（max
   0.09s）+12% 吞吐，但后台线程的轮询唤醒与 cuCtxSynchronize 落在同驻
   计时循环的 event 窗口内（evalcore 每 trial sync），P 6.4→36%（自适应
   休眠只能缓解不能消除）；论文用 ~20k 行 C++/futex 控制面同时拿到两者，
   本复现的文件+轮询近似做不到，故默认关闭、诚实声明。
3. **进程树冻结无回归**：v5 krex K4 与 v2 基线吞吐/P 均在噪声内
   （101.59 vs 104.64 cmds/min，6.0% vs 6.2%），冻结语义更完备。

**结论（诚实）**：

1. **机制目标达成**：调用级阻塞真实生效（每 ctx 拦截 6.7万–54.6万次
   launch、阻塞 52–66 次），drain 尾部大幅收紧：p95 K4 1.20→0.34–0.85s、
   K8 1.72→0.50–0.57s（−58…−71%）；K8 max 3.75→1.18s。残余长尾来自
   CPU 编译相位（driver 级无法打断，两种机制同样等）。
2. **但 P(>1ms) 未向 2.5% 收紧**：shim K4 6.62% / K8 7.81%，与 krex 相当。
   三个归因消融逐一排除：①阻塞等待 spin 占空比（park 变体，无改善）；
   ②CPU 相位兄弟未冻结（fz 变体加 SIGSTOP，无改善）；③**绑预留核**
   （np 变体去绑核：K4 P(all) 6.49→3.82%、±5% 内 80.3→90.9%，≥10ms 档
   中位 r 1.045→1.0245）——部分成立。绑核成本集中在 level3 多 kernel
   长任务（预留核 14/15 在 CCD1，launch 路径跨 CCD 延迟/频率行为差异，
   未完全定位）；K8 去绑核后 CPU 过订阅反噬（P 10.1%），绑核在 K8 仍是
   必要的 CPU 保护。gate_gpu（不绑核+相位 drain）仍是最优 P=2.49%。
3. **计时语义与保真度未被破坏**：中位 r 1.0002–1.0061、无系统性偏移；
   1–10ms 档 shim K4 中位 r=1.0000（拦截快路径开销可忽略）；tau-b 中位
   1.0（shim_K4 0.809，单个任务轨迹受扰）；翻转率 0.2–0.3 vs native
   对照 0.2。吞吐 K8 +21%（无冻结开销），shim_np K4 +9%。
4. 用户引用的 drain_wait p95 2.95s 与本报告口径不同：本处为
   entry.drain_s（holder 等 ack），krex K4 实测 p95=1.20s；K8 的
   gate_wait_s p95=4.09s 是等 gate 锁另一口径。shim 后 gate_wait≈0
   （调用级阻塞不再排队等锁）。

### 排名保真（论文 Fig.10a：30 对翻转率；Fig.10b：21 任务 tau-b）

| 配置 | 翻转率 | <2% 桶 | 中位 tau-b |
|---|---|---|---|
| native2（对照） | 0.20 | 6/18 | 1.000 |
| krex K=4 | **0.20** | 4/18 | **1.000** |
| krex K=8 | 0.20 | 6/18 | 1.000 |
| gate_gpu K=4 | 0.30 | 8/18 | 1.000 |
| ungated K=4 | 0.267 | 5/18 | **0.400** |
| ungated K=8 | 0.367 | 9/18 | **0.333** |
| krex K=4+MPS | 0.367 | 8/18 | 0.524 |

- **Fig.10b 论断复现**：KREX 全 K 的中位 tau-b=1.0（轨迹排名完全保持），
  ungated 随并发升到 0.33–0.40（排名结构破坏）——与论文方向一致。
- Fig.10a：krex K4 翻转率与 native 对照持平（0.20），翻转集中在 <2%
  微差距桶；≥25% 差距桶除 gate_gpu K2 的 1 例外全零翻转。30 对样本仍
  小于论文规模，定量百分点不强行对标。

### Q1 区域占比（论文 Fig.6b，`figs/fig6b_region.png`）

krex K=1：区域占命令墙钟**中位 19.6%**（p25 5.7% / p75 63.8%），
60% 命令 <25%（论文：中位 12%，73% <25%）。量级一致；命令更短使计时
占比略高。E3 前提（计时只占命令一小部分）成立。

### Fig.2c：context 创建驱动级串行化（`bench_ctxcreate.py`）

| 方式 | 每 context 中位 | 膨胀 |
|---|---|---|
| 串行 | 0.079s | 1.0× |
| 8 并发 | 0.403s | **5.1×** |
| 16 并发 | 0.911s | **11.5×** |

近线性膨胀证实 driver 级串行化（论文：64 并发 >30s）。这正是上下文池
避免每命令重建 context 的动机；池启动 K 个 context 仅 1.0–1.5s。

### Fig.12：保护/转发机制开销（`run_forwarding.py`，候选 3_40_s99 ≈15.4ms，N=200）

| 配置 | 单次测量中位偏移 | median-of-10 中位偏移 |
|---|---|---|
| native（噪声底） | 0µs（p95 +235µs） | 0µs（p95 +156µs） |
| KREX-serial | +868µs (+5.65%) | +862µs (+5.61%) |
| gate-on-GPU K4 | +437µs (+2.85%) | +370µs (+2.41%) |
| KREX K4 | +1006µs (+6.55%) | +952µs (+6.20%) |

论文对应值 ~62µs（0.2%）。本机开销大一个量级：Python/文件控制面 +
冻结/解冻过渡紧贴计时窗（相位粒度转发下计时循环内无 RPC，开销来自
保护机制本身与区域切换的时钟/调度瞬态）。gate < krex 的梯度与消融
反转一致。这是诚实记录的偏差，不是论文机制的否证。

## 4. 混杂与异常（如实记录）

1. **DVFS/P-state 混杂——已消除**（v1 遗留问题，v2 两步修复）：
   - v1 保温只钉 SM 时钟，native 换进程间隙显存降档（405MHz vs 满血
     13801MHz），池模式系统性偏快 ~6%（中位 r 0.943）。
   - v2 保温加 64MB 显存拷贝，实测钉住显存 13801MHz；但加重后的保温
     在 native/ungated 的**测量窗内**自由运行，反过来污染基线（池模式
     显得偏快 ~8%）。定位：ungated K1（保温不冻结）中位 r=1.004 vs
     krex K1（保温冻结）0.909，差值即保温干扰。
   - 最终修复：**所有模式测量窗保温静默**（`WARM_PAUSE.<pid>` 文件，
     论文语义下 native 本就独占 GPU，保温是测试床基础设施而非租户）。
     修复后 krex K4 中位 r=1.0045、1–10ms 档 1.0036，偏移消失。
2. **2 个 flaky 正确性命令**（2_14_s119 max_diff=3.57；2_18_s28）：
   候选自身非确定性，在部分配置失败（native×2 全过），保真统计自动排除。
3. **MPS 尾部膨胀**与**冻结/解冻过渡成本**：见 §3，单卡硬件/驱动差异。
4. 冒烟阶段修复的两个真实协议 bug（v1）：等 gate 进程不响应 drain 致
   holder 死等（NB flock 循环内 poll_drain）；连续 holder 的 ack 竞态
   （ack 按 holder pid epoch 键控——正是论文 entry epoch 的作用）。
5. v2 新增修复：Python `shared_memory` 的 resource_tracker 会在短命
   client 退出时 unlink 共享段 → 显式 unregister，生命周期由 ctxproc
   独占管理。

## 5. 结论

在单卡 RTX 5090、132 命令真实 agent trace 流、15 配置全 K 扫描上，
KREX 的核心论断**方向性复现成功**，且 v2 消除了 v1 的 DVFS 混杂：

- 区域粒度独占以 ~6% p95 膨胀换取 **3.55×** 吞吐（论文 3.4× / 2.5%）；
- 无保护共享 P=91–594%（论文 154–495%），测量不可用；
- **轨迹排名保持**：KREX 中位 tau-b=1.0 vs ungated 0.33–0.40（Fig.10b）；
- context 复用 2.56×（短命令场景主要吞吐来源）；context 创建串行化
  膨胀 5–11×（Fig.2c）；区域占比中位 19.6%（E3 前提成立）。

**未复现/反向的细节**：CPU 保护消融增益（v4 消融定位主因为绑预留核
成本而非解冻风暴）、MPS 增益（本机恶化尾部）、保护机制开销绝对值
（本机 ~0.9ms vs 论文 62µs）、多卡/异构规模。P 绝对值（~6%）未收紧到
论文 2.5%：v4 调用级 shim 证明主因不在 drain 粒度，而在绑核与单卡
切换成本（去绑核 shim_np K4 降到 3.82%，仍未及 2.5%）。差异可由单卡
规模、命令时长分布、Python 控制面与无锁频约束解释。

## 6. 复现方法

```bash
cd krex
PY=~/miniconda3/envs/toolsafe/bin/python
bash run_all2.sh          # 选流(~25min)+15配置矩阵+微基准+Fig.12+分析，共~70min
$PY run_resume2.sh        # （如需）测量窗静默修复后的受染配置重跑
bash run_shim_matrix.sh   # v4 调用级 shim K4/K8（各 ~80s）
bash run_shim_park.sh && bash run_shim_fz.sh && bash run_shim_np.sh  # 归因消融
# v5：提交全覆盖 shim + 显存准入（先 make 重编 libcuda_shim.so）
$PY run_krex.py run --mode shim --concurrency 4 \
    --stream runs/main2/stream.json --outdir runs/v5_shim_K4_final
KREX_SHIM_WATCHER=1 $PY run_krex.py run --mode shim --concurrency 4 \
    --stream runs/main2/stream.json --outdir runs/v5_shim_K4_watch
$PY run_krex.py run --mode krex --concurrency 8 --admission \
    --stream runs/main2/stream.json --outdir runs/v5_krex_K8_adm
$PY compare_shim.py       # 跨 root 对比 -> runs/shim_compare.json
~/miniconda3/envs/holekv/bin/python plot.py --root runs/main2   # 图表
```

产物：`runs/main2/{stream.json, <config>/results.jsonl+meta.json,
summary.json, analysis.txt, ctxcreate/, forwarding/, figs/*.png}`。
图表：`fig8_cdf.png`（计时比 CDF）、`fig9_bands.png`（分档箱线）、
`fig11_sweep.png`（吞吐×保真全 K 扫描）、`fig6b_region.png`（区域占比）。

### 文件清单

| 文件 | 职责 |
|---|---|
| `region.py` | 区域独占运行时（gate/drain/freeze/pin/epoch/恢复，shim/shim_fz 模式） |
| `cuda_shim.c` | v4/v5 gate 模式 LD_PRELOAD shim：dlsym hook + 调用级阻塞（v5 全提交覆盖 + opt-in drain watcher；含 v3 转发环） |
| `gatepage.py` | gate 状态 shm 页（holder_pid + epoch） |
| `compare_shim.py` | v4 跨 root 对比（shim 变体 vs main2 基线） |
| `shmring.py` | SPSC 共享内存环形 RPC（异步提交 + spin-park） |
| `ctxproc.py` | 常驻上下文进程（context 池成员，CPU slice 约束） |
| `client.py` | 每命令客户端进程（CPU 准备 + 异步转发，无 torch） |
| `native_worker.py` | E2 基线：每命令新进程（测量窗保温静默） |
| `warmer.py` | 双时钟保温（SM+显存），测量窗静默，可 drain/冻结 |
| `run_krex.py` | dispatcher：选流 + 实验驱动 + 看门狗 + 退役替换（v5：--admission 共享预算 backfill 准入） |
| `analyze.py` | Q1–Q4 + 分位数/CDF/tau-b/命令画像 |
| `bench_ctxcreate.py` | Fig.2c context 创建串行化微基准 |
| `run_forwarding.py` | Fig.12 保护/转发开销实验 |
| `plot.py` | Fig.6b/8/9/11 风格图表（holekv env 的 matplotlib） |
| `run_all2.sh` / `run_resume2.sh` | 全矩阵批跑 / 修复后重跑 |