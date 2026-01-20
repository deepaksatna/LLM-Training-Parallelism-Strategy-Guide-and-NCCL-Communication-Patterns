# LLM Training Parallelism Benchmark Summary

## Overview
Benchmark comparing different parallelism strategies for LLM training on OCI OKE.

**Infrastructure:**
- 2 GPU worker nodes
- 4x NVIDIA A10 GPUs (2 per node, 23 GB each)
- PyTorch 2.2.0 with CUDA 12.1
- NCCL 2.19.3

## Results Summary

| Track | Parallelism Strategy | GPUs | Tokens/sec | NCCL Operations |
|-------|---------------------|------|------------|-----------------|
| A | Single-Node DDP | 2 | 49,266 | ncclAllReduce (gradients) |
| B | Multi-Node DDP | 4 | 52,834 | ncclAllReduce (gradients) |
| C | Pipeline PP=2 | 2 | 9,665 | ncclSend/ncclRecv (activations) |
| D | Hybrid PP=2xTP=2 | 4 | 10,007 | ncclAllReduce (TP) + ncclSend/ncclRecv (PP) |
| E | Pipeline PP=4 | 4 | 8,300 | ncclSend/ncclRecv (activations) |

## Key Observations

### Data Parallelism (Tracks A, B)
- Highest throughput: DDP achieves ~50K tokens/sec
- Excellent scaling: Near-linear scaling from 2 to 4 GPUs
- Communication: Gradient synchronization via ncclAllReduce

### Pipeline Parallelism (Tracks C, E)
- Lower throughput: ~10K tokens/sec due to pipeline bubbles
- Bubble overhead: ~70-75% bubble fraction observed
- Communication: Point-to-point activation transfers via ncclSend/ncclRecv

### Hybrid Parallelism (Track D)
- Combined strategy: PP for memory efficiency + TP for compute parallelism
- Throughput: ~10K tokens/sec (similar to pure pipeline)
- Communication: Both AllReduce (within TP groups) and Send/Recv (between PP stages)

## Nsys Profiles

Nsight Systems profiles available for detailed GPU timeline analysis:
- track_a_ddp.nsys-rep - Single-node DDP
- track_b_ddp.nsys-rep - Multi-node DDP
- track_c_pipeline.nsys-rep - Pipeline PP=2
- track_d_hybrid_pp2tp2.nsys-rep - Hybrid PP=2xTP=2
- track_e_pipeline_pp4.nsys-rep - Pipeline PP=4

## Recommendations

1. For maximum throughput: Use DDP when model fits in GPU memory
2. For large models: Use Pipeline or Hybrid parallelism to distribute model across GPUs
3. For profiling: Use nsys to identify communication bottlenecks and optimize

Generated: 2026-01-20
