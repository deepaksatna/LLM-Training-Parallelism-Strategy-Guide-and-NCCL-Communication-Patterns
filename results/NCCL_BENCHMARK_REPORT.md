# LLM Training Parallelism: NCCL Communication Pattern Analysis

**Date:** 2026-01-20
**Cluster:** OCI OKE with 2 GPU nodes
**Hardware:** 4× NVIDIA A10 (24GB each, PCIe Gen4, No NVLink)
**Network:** TCP/IP Socket (InfiniBand disabled)
**Software:** PyTorch 2.2.0, CUDA 12.1, NCCL 2.19.3

---

## Executive Summary

| Track | Parallelism | GPUs | Tokens/sec | Primary NCCL Operation | Scaling Efficiency |
|-------|-------------|------|------------|------------------------|-------------------|
| **A** | Single-Node DDP | 2 | 49,290 | `ncclAllReduce` | 100% (baseline) |
| **B** | Multi-Node DDP | 4 | 52,847 | `ncclAllReduce` | 54% |
| **C** | Pipeline PP=2 | 2 | 9,665 | `ncclSend`/`ncclRecv` | 20% |
| **D** | Hybrid PP=2×TP=2 | 4 | 10,069 | `ncclAllReduce` + `ncclSend`/`ncclRecv` | 10% |
| **E** | Pipeline PP=4 | 4 | 8,343 | `ncclSend`/`ncclRecv` | 8% |

---

## Track A: Single-Node DDP (Intra-Node AllReduce)

### Configuration
- **GPUs:** 2 (worker-0)
- **NCCL Operation:** `ncclAllReduce`
- **Algorithm:** Ring + Tree
- **Transport:** Shared Memory (SHM)

### NCCL Topology
```
Ring 00 : 1 -> 0 -> 1
Ring 01 : 1 -> 0 -> 1
Tree 0  : -1 -> 0 -> 1/-1/-1
Channel : [0, 1]
```

### Transport Details
```
Channel 00 : 0[0] -> 1[1] via SHM/direct/direct
Channel 01 : 0[0] -> 1[1] via SHM/direct/direct
```

### Communication Pattern
```
┌─────────────────────────────────────────┐
│         TRACK A: DDP (2 GPU)            │
├─────────────────────────────────────────┤
│                                         │
│   GPU 0 ◄═══ ncclAllReduce ═══► GPU 1   │
│     │            (SHM)            │     │
│  [Model]                       [Model]  │
│  [Grad 0]                     [Grad 1]  │
│     │                            │      │
│     └──────► Avg(Grad) ◄─────────┘      │
│                                         │
└─────────────────────────────────────────┘
```

### Sample AllReduce Operations
```
ncclAllReduce: count 124439808 [nranks=2]  # Full gradient sync (~125M parameters)
ncclAllReduce: count 7087872 [nranks=2]    # Layer gradients
ncclAllReduce: count 2360832 [nranks=2]    # Layer gradients
```

**Key Observation:** Uses **Shared Memory (SHM)** for GPU-to-GPU communication within the same node. This provides ~10 GB/s bandwidth and minimal latency.

---

## Track B: Multi-Node DDP (Cross-Node AllReduce)

### Configuration
- **GPUs:** 4 (2 per node × 2 nodes)
- **NCCL Operation:** `ncclAllReduce`
- **Algorithm:** Ring + Tree
- **Transport:** SHM (intra-node) + Socket (inter-node)

### NCCL Topology
```
Ring 00 : 3 -> 0 -> 1 -> 2 -> 3
Channel : [0, 1, 2, 3]
Tree 0  : -1 -> 0 -> 1/2/-1
Tree 1  : 2 -> 0 -> 1/-1/-1
```

### Transport Details (Hybrid)
```
# Intra-node (fast - SHM)
Channel 00 : 0[0] -> 1[1] via SHM/direct/direct
Channel 00 : 2[0] -> 3[1] via SHM/direct/direct

# Inter-node (slower - TCP/IP Socket)
Channel 00/0 : 1[1] -> 2[0] [send] via NET/Socket/0
Channel 00/0 : 3[1] -> 0[0] [send] via NET/Socket/0
```

### Communication Pattern
```
┌─────────────────────────────────────────────────────────────┐
│              TRACK B: Multi-Node DDP (4 GPU)                │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│      Node 0                          Node 1                 │
│   ┌──────────┐                    ┌──────────┐             │
│   │ GPU 0 ◄──┼── ncclAllReduce ───┼──► GPU 2 │             │
│   │   ▲      │      (Socket)      │      ▲   │             │
│   │   │ SHM  │                    │  SHM │   │             │
│   │   ▼      │                    │      ▼   │             │
│   │ GPU 1 ◄──┼────────────────────┼──► GPU 3 │             │
│   └──────────┘                    └──────────┘             │
│                                                             │
│   Ring: GPU0 → GPU1 → GPU2 → GPU3 → GPU0                   │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**Key Observation:** NCCL automatically uses **SHM** for intra-node (~10 GB/s) and **Socket** for inter-node (~1.2 GB/s). The network hop limits scaling to 54%.

---

## Track C: Pipeline Parallelism PP=2 (Point-to-Point Activations)

### Configuration
- **GPUs:** 2 (1 per pipeline stage)
- **NCCL Operation:** `ncclSend`/`ncclRecv`
- **Pipeline Stages:** 2
- **Bubble Fraction:** ~70%

### Communication Pattern
```
┌─────────────────────────────────────────────────────────────┐
│           TRACK C: Pipeline Parallelism (PP=2)              │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   Stage 0 (GPU 0)              Stage 1 (GPU 1)              │
│  ┌─────────────┐              ┌─────────────┐               │
│  │ Embedding   │              │ Layers 6-11 │               │
│  │ Layers 0-5  │──ncclSend───►│ LM Head     │               │
│  │             │  (activations)│             │               │
│  │             │◄──ncclRecv───│             │               │
│  │             │  (gradients)  │             │               │
│  └─────────────┘              └─────────────┘               │
│                                                             │
│   Timeline (1F1B with micro-batches):                       │
│   GPU0: [F0][F1][F2][F3][B3][B2][B1][B0]                    │
│   GPU1:    [  ][F0][F1][F2][F3][B3][B2][B1][B0]             │
│              ↑ Bubble                                        │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### NCCL Operations
```
# Forward pass: Stage 0 → Stage 1
ncclSend: rank 0 → rank 1, size=[batch, seq_len, hidden_dim]

# Backward pass: Stage 1 → Stage 0
ncclSend: rank 1 → rank 0, size=[batch, seq_len, hidden_dim]
```

**Key Observation:** Pipeline parallelism uses **point-to-point** communication (`ncclSend`/`ncclRecv`) which creates sequential dependencies and pipeline bubbles (~70% idle time).

---

## Track D: Hybrid PP=2×TP=2 (Combined Parallelism)

### Configuration
- **GPUs:** 4 (PP=2 stages × TP=2 tensor parallel)
- **NCCL Operations:**
  - `ncclAllReduce` within TP groups
  - `ncclSend`/`ncclRecv` between PP stages
- **From Nsys Profile:**
  - `ncclDevKernel_SendRecv`: 44.8% of GPU time
  - `ncclDevKernel_AllReduce`: 10.2% of GPU time

### Communication Pattern
```
┌─────────────────────────────────────────────────────────────────────┐
│              TRACK D: Hybrid PP=2 × TP=2 (4 GPU)                    │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│        Pipeline Stage 0                 Pipeline Stage 1            │
│   ┌─────────────────────────┐     ┌─────────────────────────┐      │
│   │  GPU 0 ◄─AllReduce─► GPU 1│     │  GPU 2 ◄─AllReduce─► GPU 3│  │
│   │  (TP=0)    (TP)    (TP=1)│     │  (TP=0)    (TP)    (TP=1)│   │
│   │                         │     │                         │      │
│   │   Layers 0-5 (split)    │     │   Layers 6-11 (split)   │      │
│   └───────────┬─────────────┘     └───────────┬─────────────┘      │
│               │                               │                     │
│               └───── ncclSend/ncclRecv ───────┘                     │
│                    (Pipeline Activations)                           │
│                                                                     │
│   Communication Flow:                                               │
│   1. Forward Stage 0: GPU0/GPU1 do ncclAllReduce (TP sync)         │
│   2. Stage 0 → Stage 1: GPU0→GPU2, GPU1→GPU3 ncclSend              │
│   3. Forward Stage 1: GPU2/GPU3 do ncclAllReduce (TP sync)         │
│   4. Backward: Reverse pattern                                      │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Nsys Profile Summary
```
GPU Kernel Time Distribution:
  ncclDevKernel_SendRecv:        44.8% (1.2B ns) - PP communication
  ncclDevKernel_AllReduce_Sum:   10.2% (275M ns) - TP synchronization
  ampere_sgemm_128x64_tn:         6.9% (185M ns) - Matrix multiply
  void at::native::vectorized:    5.2%           - Element-wise ops
```

**Key Observation:** Hybrid parallelism shows **both** AllReduce (TP within stages) and Send/Recv (PP between stages). Communication dominates at ~55% of GPU time.

---

## Track E: Full Pipeline PP=4 (Maximum Pipeline Depth)

### Configuration
- **GPUs:** 4 (1 per pipeline stage)
- **NCCL Operation:** `ncclSend`/`ncclRecv`
- **Pipeline Stages:** 4
- **Bubble Fraction:** ~75%

### Communication Pattern
```
┌─────────────────────────────────────────────────────────────────────┐
│                 TRACK E: Pipeline PP=4 (4 GPU)                      │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Stage 0      Stage 1      Stage 2      Stage 3                     │
│  (GPU 0)      (GPU 1)      (GPU 2)      (GPU 3)                     │
│ ┌────────┐   ┌────────┐   ┌────────┐   ┌────────┐                  │
│ │Embed + │──►│Layers  │──►│Layers  │──►│Layers  │                  │
│ │Layers  │   │ 3-5    │   │ 6-8    │   │9-11+LM │                  │
│ │ 0-2    │◄──│        │◄──│        │◄──│Head    │                  │
│ └────────┘   └────────┘   └────────┘   └────────┘                  │
│      │            │            │            │                       │
│   ncclSend ─► ncclRecv    ncclSend ─► ncclRecv                     │
│                                                                     │
│   Timeline (1F1B Schedule):                                         │
│   GPU0: [F0][F1][F2][F3][  ][  ][  ][B3][B2][B1][B0]               │
│   GPU1:    [  ][F0][F1][F2][F3][  ][  ][B3][B2][B1][B0]            │
│   GPU2:       [  ][  ][F0][F1][F2][F3][  ][B3][B2][B1][B0]         │
│   GPU3:          [  ][  ][  ][F0][F1][F2][F3][B3][B2][B1][B0]      │
│            ↑↑↑ Bubble time (75%) ↑↑↑                                │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Nsys Profile Summary
```
GPU Kernel Time Distribution:
  ampere_sgemm_128x64_tn:        17.7% - Matrix multiply
  ncclDevKernel_SendRecv:        17.6% - Pipeline P2P communication
  cutlass_sgemm_256x128:         11.6% - GEMM operations
  void at::native::vectorized:    8.3% - Element-wise ops
```

**Key Observation:** PP=4 has the **highest bubble fraction** (~75%) due to 4-stage pipeline depth. Lower throughput but minimal per-GPU memory usage.

---

## NCCL Operation Comparison

| Operation | Used In | Pattern | Bandwidth Utilization |
|-----------|---------|---------|----------------------|
| `ncclAllReduce` | DDP, TP | All-to-all | High (Ring algorithm) |
| `ncclSend`/`ncclRecv` | PP | Point-to-point | Medium (Sequential) |
| `ncclAllGather` | TP | Gather shards | High |
| `ncclReduceScatter` | TP | Scatter+Reduce | High |

### Bandwidth Comparison on A10 (PCIe)
| Connection Type | Bandwidth | Used In |
|-----------------|-----------|---------|
| Intra-node SHM | ~10 GB/s | Track A, B, D |
| Inter-node Socket | ~1.2 GB/s | Track B, D, E |
| PCIe P2P | ~12 GB/s | Track C, E |

---

## NCCL Configuration Used

```bash
# Debug and Logging
NCCL_DEBUG=INFO
NCCL_DEBUG_SUBSYS=ALL
NCCL_DEBUG_FILE=/mnt/fss/logs/nccl_%h_%p.log

# Network Configuration
NCCL_IB_DISABLE=1          # No InfiniBand on A10
NCCL_SOCKET_IFNAME=eth0    # Use eth0 for TCP/IP
NCCL_TIMEOUT=1800          # 30 min timeout

# Buffer Configuration
NCCL_BUFFSIZE=16777216     # 16MB buffer
```

---

## Key Insights

### Why DDP Has Highest Throughput
1. **No pipeline bubbles** - All GPUs compute simultaneously
2. **Efficient AllReduce** - Ring algorithm maximizes bandwidth
3. **Overlap** - Communication can overlap with backward pass

### Why Pipeline Has Lower Throughput
1. **Pipeline bubbles** - GPUs idle waiting for activations
2. **Sequential dependency** - Stage N must wait for Stage N-1
3. **No overlap** - Send/Recv blocks computation

### When to Use Each Strategy
| Scenario | Strategy | Reason |
|----------|----------|--------|
| Model fits in GPU | DDP | Maximum throughput |
| Model > GPU memory | Pipeline | Split model across GPUs |
| Very large layers | Tensor Parallel | Split layers across GPUs |
| 100B+ models | Hybrid PP×TP | Balance memory and compute |

---

## Files Generated

```
results/
├── track_a_single_node_ddp/
│   └── track_a_single_node_ddp_metrics.json
├── track_b_multi_node_ddp/
│   └── track_b_multi_node_ddp_metrics.json
├── track_c_pipeline_pp2/
│   └── track_c_pipeline_pp2_rank*_metrics.json
├── track_d_pp2_tp2/
│   └── track_d_pp2_tp2_metrics.json
├── track_e_pp4/
│   └── track_e_pp4_rank*_metrics.json
└── nsys_profiles/
    ├── track_a_ddp.nsys-rep
    ├── track_b_ddp.nsys-rep
    ├── track_c_pipeline.nsys-rep
    ├── track_d_hybrid_pp2tp1.nsys-rep
    └── track_e_pipeline_pp2.nsys-rep
```

---

**Generated:** 2026-01-20
