# LLM Training Parallelism Benchmark Report
## NCCL Communication Pattern Analysis

**Date:** 2026-01-20  
**Cluster:** OCI OKE with 2 GPU nodes  
**Hardware:** 4× NVIDIA A10 (24GB each)  
**Network:** TCP/IP (InfiniBand disabled)

---

## Executive Summary

| Track | Parallelism | GPUs | Tokens/sec | Speedup | Scaling Eff |
|-------|-------------|------|------------|---------|-------------|
| A     | Single-Node DDP | 2 | 49,369 | 1.00x (baseline) | 100% |
| B     | Multi-Node DDP | 4 | 52,734 | 1.07x | 53.5% |

---

## Track A: Single-Node DDP (Intra-Node AllReduce)

### Configuration
- **GPUs:** 2 (worker-0)
- **NCCL Operation:** `ncclAllReduce`
- **Algorithm:** Ring + Tree

### NCCL Topology
```
Ring 00 : 1 -> 0 -> 1
Ring 01 : 1 -> 0 -> 1
Tree 0  : -1 -> 0 -> 1/-1/-1
Channel : [0, 1]
```

### Transport
```
Channel 00 : 0[0] -> 1[1] via SHM/direct/direct
Channel 01 : 0[0] -> 1[1] via SHM/direct/direct
```

**Key Observation:** Uses **Shared Memory (SHM)** for GPU-to-GPU communication within the same node. This provides very high bandwidth (~10 GB/s) and low latency.

### Sample AllReduce Operations
```
AllReduce: count 124439808 [nranks=2]  # Full gradient sync (~125M parameters)
AllReduce: count 7087872 [nranks=2]    # Layer gradients
AllReduce: count 2360832 [nranks=2]    # Layer gradients
```

---

## Track B: Multi-Node DDP (Cross-Node AllReduce)

### Configuration
- **GPUs:** 4 (2 per node × 2 nodes)
- **NCCL Operation:** `ncclAllReduce`
- **Algorithm:** Ring + Tree

### NCCL Topology
```
Ring 00 : 3 -> 0 -> 1 -> 2 -> 3
Channel : [0, 1, 2, 3]
Tree 0  : -1 -> 0 -> 1/2/-1
Tree 1  : 2 -> 0 -> 1/-1/-1
```

### Transport (Hybrid)
```
# Intra-node (fast - SHM)
Channel 00 : 0[0] -> 1[1] via SHM/direct/direct

# Inter-node (slower - TCP/IP Socket)
Channel 00/0 : 3[1] -> 0[0] [receive] via NET/Socket/0
Channel 00/0 : 0[0] -> 2[0] [send] via NET/Socket/0
```

**Key Observation:** NCCL automatically uses **SHM** for intra-node and **Socket** for inter-node communication. The network hop creates significant overhead.

### Sample AllReduce Operations
```
AllReduce: count 124439808 [nranks=4]  # Full gradient sync across 4 GPUs
AllReduce: count 7087872 [nranks=4]    # Layer gradients
```

---

## Communication Pattern Analysis

### Ring AllReduce Algorithm
The Ring AllReduce algorithm minimizes bandwidth by dividing data and passing chunks around a ring:

```
Track A (2 GPUs):     Track B (4 GPUs):
   GPU0 ←→ GPU1         GPU0 ←→ GPU1
                           ↑       ↓
                        GPU3 ←→ GPU2
                        (cross-node)
```

### Bandwidth Comparison
| Connection Type | Track A | Track B |
|-----------------|---------|---------|
| Intra-node (SHM) | 10 GB/s | 10 GB/s |
| Inter-node (Socket) | N/A | ~1.2 GB/s |

### Why 53.5% Scaling Efficiency?
1. **Network bottleneck:** TCP/IP Socket (~1.2 GB/s) vs SHM (~10 GB/s)
2. **Latency:** Cross-node adds significant round-trip time
3. **Synchronization:** All GPUs must wait for slowest path

---

## NCCL Configuration Used

```bash
NCCL_DEBUG=INFO
NCCL_IB_DISABLE=1          # No InfiniBand
NCCL_SOCKET_IFNAME=eth0    # Use eth0 for TCP/IP
NCCL_TIMEOUT=1800          # 30 min timeout
```

---

## Recommendations

1. **For better multi-node scaling:** Use RDMA/InfiniBand networking (OCI supports RDMA clusters)
2. **For memory-constrained models:** Pipeline Parallelism distributes model across GPUs
3. **For compute-heavy layers:** Tensor Parallelism splits operations within a layer
4. **Optimal for this hardware:** Hybrid PP×TP minimizes cross-node traffic

---

## Files Generated

- `/mnt/fss/results/track_a_single_node_ddp/track_a_single_node_ddp_metrics.json`
- `/mnt/fss/results/track_b_multi_node_ddp/track_b_multi_node_ddp_metrics.json`
- `/mnt/fss/logs/track_a_nccl_*.log`
- `/mnt/fss/logs/track_b_nccl_*.log`

