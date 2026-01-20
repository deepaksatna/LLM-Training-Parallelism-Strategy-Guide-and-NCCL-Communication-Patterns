# LLM Training Parallelism Strategy Comparison

## Overview

This benchmark compares different parallelism strategies for LLM training, demonstrating how NCCL communication patterns (`ncclAllReduce`, `ncclSend`, `ncclRecv`) affect throughput and scaling efficiency.

## Infrastructure

| Component | Specification |
|-----------|---------------|
| **Platform** | Oracle Cloud Infrastructure (OCI) OKE |
| **GPU Nodes** | 2 worker nodes |
| **GPUs** | 4× NVIDIA A10 (24 GB each, PCIe Gen4) |
| **Interconnect** | No NVLink (PCIe only) |
| **Network** | TCP/IP Socket (InfiniBand disabled) |
| **Software** | PyTorch 2.2.0, CUDA 12.1, NCCL 2.19.3 |

---

## Results Summary

| Track | Strategy | GPUs | Tokens/sec | NCCL Operations | Scaling Efficiency |
|-------|----------|------|------------|-----------------|-------------------|
| **A** | Single-Node DDP | 2 | **49,290** | `ncclAllReduce` (gradients) | 100% (baseline) |
| **B** | Multi-Node DDP | 4 | **52,847** | `ncclAllReduce` (gradients) | 54% |
| **C** | Pipeline PP=2 | 2 | **9,665** | `ncclSend`/`ncclRecv` (activations) | 20% |
| **D** | Hybrid PP=2×TP=2 | 4 | **10,069** | `ncclAllReduce` (TP) + `ncclSend`/`ncclRecv` (PP) | 10% |
| **E** | Pipeline PP=4 | 4 | **8,343** | `ncclSend`/`ncclRecv` (activations) | 8% |

---

## Detailed Track Analysis

### Track A: Single-Node DDP (Baseline)

| Metric | Value |
|--------|-------|
| Configuration | 2 GPUs on single node |
| Throughput | 49,290 tokens/sec |
| NCCL Operation | `ncclAllReduce` |
| Transport | Shared Memory (SHM) |
| Memory/GPU | ~0.74 GB |

**Communication Pattern:** Gradient synchronization via Ring AllReduce over SHM (~10 GB/s bandwidth)

---

### Track B: Multi-Node DDP

| Metric | Value |
|--------|-------|
| Configuration | 4 GPUs across 2 nodes |
| Throughput | 52,847 tokens/sec |
| Scaling Efficiency | 54% vs ideal |
| NCCL Operation | `ncclAllReduce` |
| Transport | SHM (intra) + Socket (inter) |

**Communication Pattern:** Ring AllReduce with hybrid transport - SHM for intra-node, TCP/IP Socket (~1.2 GB/s) for inter-node

**Why 54% Scaling?** Network bottleneck from TCP/IP Socket limiting cross-node gradient synchronization

---

### Track C: Pipeline Parallelism PP=2

| Metric | Value |
|--------|-------|
| Configuration | 2 pipeline stages, 1 GPU each |
| Throughput | 9,665 tokens/sec |
| Bubble Fraction | ~70% |
| NCCL Operation | `ncclSend`/`ncclRecv` |
| Memory/GPU | ~0.57 GB (model split) |

**Communication Pattern:** Point-to-point activation transfer between stages

**Why Lower Throughput?** Pipeline bubbles - GPUs idle waiting for activations from previous stage

---

### Track D: Hybrid PP=2×TP=2

| Metric | Value |
|--------|-------|
| Configuration | 2 PP stages × 2 TP parallel |
| Throughput | 10,069 tokens/sec |
| NCCL Operations | AllReduce (TP) + Send/Recv (PP) |
| Communication Time | ~55% of GPU time |

**Nsys Profile Breakdown:**
- `ncclDevKernel_SendRecv`: 44.8% (PP communication)
- `ncclDevKernel_AllReduce`: 10.2% (TP synchronization)
- `ampere_sgemm`: 6.9% (compute)

**Communication Pattern:** Within-stage AllReduce for TP + between-stage Send/Recv for PP

---

### Track E: Pipeline PP=4

| Metric | Value |
|--------|-------|
| Configuration | 4 pipeline stages, 1 GPU each |
| Throughput | 8,343 tokens/sec |
| Bubble Fraction | ~75% |
| NCCL Operation | `ncclSend`/`ncclRecv` |
| Memory/GPU | ~2.3 GB |

**Communication Pattern:** Chain of point-to-point transfers: GPU0 → GPU1 → GPU2 → GPU3

**Why Lowest Throughput?** Deepest pipeline = highest bubble fraction (~75% GPU idle time)

---

## Key Observations

### Data Parallelism (Tracks A, B)
- **Highest throughput** (~50K tokens/sec) - all GPUs compute simultaneously
- **Near-linear scaling** within node, limited by network across nodes
- **Best for:** Models that fit in GPU memory
- **NCCL:** `ncclAllReduce` with Ring algorithm

### Pipeline Parallelism (Tracks C, E)
- **Lower throughput** (~8-10K tokens/sec) due to pipeline bubbles
- **Memory efficient** - model split across GPUs
- **Best for:** Large models that don't fit in single GPU
- **NCCL:** `ncclSend`/`ncclRecv` (point-to-point)

### Hybrid Parallelism (Track D)
- **Combined benefits** - PP for memory, TP for compute
- **Complex communication** - both AllReduce and Send/Recv
- **Best for:** Very large models (100B+ parameters)
- **NCCL:** Mixed operations

---

## Strategy Selection Guide

| Model Size | GPU Memory | Recommended Strategy | Reason |
|------------|------------|---------------------|--------|
| < 10B params | Fits in 1 GPU | DDP | Maximum throughput |
| 10-50B params | Fits in node | DDP + TP | Balance memory/throughput |
| 50-100B params | Exceeds node | Pipeline or Hybrid | Split across nodes |
| > 100B params | Very large | Hybrid PP×TP×DP | Full parallelism |

---

## Nsys Profiles

Nsight Systems profiles available for detailed GPU timeline analysis:

| Profile | Track | Size | Key Patterns |
|---------|-------|------|--------------|
| `track_a_ddp.nsys-rep` | A | 8.5 MB | AllReduce dominates |
| `track_b_ddp.nsys-rep` | B | 8.8 MB | Cross-node AllReduce visible |
| `track_c_pipeline.nsys-rep` | C | 8.4 MB | Send/Recv + bubbles |
| `track_d_hybrid_pp2tp1.nsys-rep` | D | 15 MB | Mixed AllReduce + Send/Recv |
| `track_e_pipeline_pp2.nsys-rep` | E | 30 MB | Sequential Send/Recv chain |

---

## Recommendations

1. **For maximum throughput:** Use DDP when model fits in GPU memory
2. **For large models:** Use Pipeline or Hybrid parallelism to distribute model across GPUs
3. **For very large models (100B+):** Use Hybrid PP×TP with careful tuning
4. **For profiling:** Use `nsys` to identify communication bottlenecks
5. **For production:** Test on target hardware (A100/H100) - results will differ significantly

---

## Hardware Note

> These benchmarks were conducted on NVIDIA A10 GPUs (24GB, PCIe, no NVLink). Results on datacenter GPUs (A100, H100, H200, GB200) with NVLink and InfiniBand will show:
> - Higher absolute throughput
> - Better scaling efficiency for Tensor Parallelism
> - Lower pipeline bubble overhead
> - More efficient Hybrid parallelism

---

**Generated:** 2026-01-20
**Infrastructure:** Oracle Cloud Infrastructure (OCI) OKE
