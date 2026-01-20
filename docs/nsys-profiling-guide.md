# Nsight Systems (nsys) Profiling Guide for LLM Training

This guide explains how to use NVIDIA Nsight Systems to profile distributed LLM training workloads and analyze NCCL communication patterns.

## Table of Contents
- [Overview](#overview)
- [Prerequisites](#prerequisites)
- [Finding nsys on Your System](#finding-nsys-on-your-system)
- [Profiling Commands](#profiling-commands)
- [Understanding Output Files](#understanding-output-files)
- [Viewing Profiles](#viewing-profiles)
- [NCCL Communication Analysis](#nccl-communication-analysis)
- [Best Practices](#best-practices)

---

## Overview

Nsight Systems provides system-wide performance analysis for GPU-accelerated applications. For LLM training, it helps identify:

- **CUDA kernel execution patterns** - GPU compute utilization
- **NCCL communication patterns** - AllReduce, Send/Recv, AllGather operations
- **CPU-GPU synchronization** - Potential bottlenecks
- **Memory operations** - Allocation and transfer patterns
- **Pipeline bubble time** - Idle periods in pipeline parallelism

---

## Prerequisites

1. **NVIDIA GPU** with CUDA support
2. **Nsight Systems** installed (comes with CUDA Toolkit or Nsight Compute)
3. **PyTorch** with NCCL backend
4. **Root/sudo access** (optional, for full system tracing)

---

## Finding nsys on Your System

### On OCI OKE GPU Nodes (NGC Container)

```bash
# Common locations
/opt/nvidia/nsight-compute/2023.1.1/host/target-linux-x64/nsys
/opt/nvidia/nsight-systems/2023.1.1/bin/nsys
/usr/local/cuda/bin/nsys

# Find nsys on your system
find /opt -name "nsys" -type f 2>/dev/null
which nsys
```

### Set Environment Variable for Convenience

```bash
export NSYS=/opt/nvidia/nsight-compute/2023.1.1/host/target-linux-x64/nsys
# Verify
$NSYS --version
```

---

## Profiling Commands

### Basic Profiling (Single GPU)

```bash
$NSYS profile \
    --trace=cuda,nvtx,osrt \
    --output=/path/to/profile \
    --force-overwrite=true \
    python train.py
```

### DDP Training (Data Parallelism)

```bash
export NSYS=/opt/nvidia/nsight-compute/2023.1.1/host/target-linux-x64/nsys
export OUTPUT_DIR=/mnt/fss/nsys_profiles

$NSYS profile \
    --trace=cuda,nvtx,osrt \
    --cuda-memory-usage=true \
    --output=${OUTPUT_DIR}/ddp_profile \
    --force-overwrite=true \
    --stats=true \
    torchrun \
        --nproc_per_node=2 \
        --master_addr=localhost \
        --master_port=29500 \
        train_ddp.py \
            --batch_size=4 \
            --num_steps=10
```

### Pipeline Parallelism

```bash
$NSYS profile \
    --trace=cuda,nvtx,osrt \
    --cuda-memory-usage=true \
    --output=${OUTPUT_DIR}/pipeline_profile \
    --force-overwrite=true \
    --stats=true \
    torchrun \
        --nproc_per_node=2 \
        --master_addr=localhost \
        --master_port=29500 \
        train_pipeline.py \
            --pp_size=2 \
            --micro_batch_size=2 \
            --num_micro_batches=4 \
            --num_steps=10
```

### Multi-Node DDP Training

```bash
# On each node, run nsys separately
$NSYS profile \
    --trace=cuda,nvtx,osrt \
    --cuda-memory-usage=true \
    --output=${OUTPUT_DIR}/multinode_rank${RANK}_profile \
    --force-overwrite=true \
    torchrun \
        --nnodes=2 \
        --node_rank=${RANK} \
        --nproc_per_node=2 \
        --master_addr=${MASTER_ADDR} \
        --master_port=29500 \
        train_ddp.py
```

### Hybrid Parallelism (PP x TP)

```bash
$NSYS profile \
    --trace=cuda,nvtx,osrt \
    --cuda-memory-usage=true \
    --output=${OUTPUT_DIR}/hybrid_profile \
    --force-overwrite=true \
    --stats=true \
    torchrun \
        --nproc_per_node=4 \
        --master_addr=localhost \
        --master_port=29500 \
        train_hybrid.py \
            --pp_size=2 \
            --tp_size=2 \
            --num_steps=10
```

---

## Profiling Options Explained

| Option | Description |
|--------|-------------|
| `--trace=cuda` | Capture CUDA API calls and kernel executions |
| `--trace=nvtx` | Capture NVTX annotations (PyTorch uses these) |
| `--trace=osrt` | Capture OS runtime calls (threads, syscalls) |
| `--cuda-memory-usage=true` | Track GPU memory allocations |
| `--output=<path>` | Output file path (without extension) |
| `--force-overwrite=true` | Overwrite existing profile |
| `--stats=true` | Print summary statistics after profiling |
| `--duration=<seconds>` | Limit profiling duration |
| `--delay=<seconds>` | Delay before starting capture |

### Advanced Options

```bash
# Full system tracing (requires sudo)
sudo $NSYS profile \
    --trace=cuda,nvtx,osrt,cudnn,cublas \
    --cudabacktrace=all \
    --cuda-memory-usage=true \
    --gpuctxsw=true \
    --output=/path/to/profile \
    <command>

# Profile specific duration (skip warmup)
$NSYS profile \
    --delay=5 \
    --duration=30 \
    --trace=cuda,nvtx \
    <command>
```

---

## Understanding Output Files

After profiling, you'll see:

```
/path/to/profile.nsys-rep   # Main profile file (open in Nsight Systems GUI)
/path/to/profile.sqlite     # SQLite database with raw data
```

### Command-Line Statistics

When using `--stats=true`, nsys prints summary statistics:

```
CUDA API Statistics:
  Time (%)  Total Time (ns)  Num Calls    Avg (ns)  Function
  --------  ---------------  ---------  ----------  --------
     45.2%      123456789        256      482253    cudaLaunchKernel
     32.1%       87654321        128      684799    cudaMemcpyAsync

CUDA Kernel Statistics:
  Time (%)  Total Time (ns)  Instances    Avg (ns)  Name
  --------  ---------------  ---------  ----------  ----
     25.3%       69123456        256      269935    ncclDevKernel_AllReduce_Sum_f32_RING_LL
     15.2%       41234567        512       80536    volta_fp16_s884gemm_...
```

### Export to JSON (for programmatic analysis)

```bash
$NSYS stats --report cuda_gpu_kern_sum \
    --format json \
    --output report.json \
    profile.nsys-rep
```

---

## Viewing Profiles

### Nsight Systems GUI (Recommended)

1. **Download** Nsight Systems from [NVIDIA Developer](https://developer.nvidia.com/nsight-systems)
2. **Copy** the `.nsys-rep` file to your local machine
3. **Open** in Nsight Systems GUI

```bash
# Sync profiles to local machine
rsync -avz user@gpu-node:/mnt/fss/nsys_profiles/*.nsys-rep ./local_profiles/
```

### GUI Navigation Tips

- **Timeline View**: Shows GPU kernels, CUDA API, NCCL operations
- **Events View**: Lists all captured events with timing
- **Statistics View**: Aggregated metrics by kernel/API
- **Filter by**: Process, Thread, or Stream

---

## NCCL Communication Analysis

### What to Look For

#### Data Parallelism (DDP)
- **ncclAllReduce** kernels after each backward pass
- Pattern: `ncclDevKernel_AllReduce_Sum_f32_RING_LL`
- Should see AllReduce after gradient computation

#### Pipeline Parallelism
- **ncclSend** and **ncclRecv** kernels
- Pattern: `ncclDevKernel_SendRecv`
- Should see Send/Recv between pipeline stages

#### Tensor Parallelism
- **ncclAllReduce** within forward pass (for column parallel)
- **ncclAllGather** for combining outputs
- Higher frequency than DDP

### Identifying Communication Bottlenecks

```
# Look for these patterns in the timeline:

1. Long NCCL kernel duration → Communication bound
2. Large gaps between kernels → Pipeline bubbles
3. Synchronization waits → Load imbalance
4. Memory copy overlapping → Good overlap
```

### Typical NCCL Kernel Names

| Pattern | NCCL Operation | Use Case |
|---------|----------------|----------|
| `ncclDevKernel_AllReduce_*` | AllReduce | DDP gradients, TP outputs |
| `ncclDevKernel_SendRecv` | Send/Recv | Pipeline activations |
| `ncclDevKernel_AllGather_*` | AllGather | Tensor Parallelism |
| `ncclDevKernel_ReduceScatter_*` | ReduceScatter | ZeRO, FSDP |
| `ncclDevKernel_Broadcast_*` | Broadcast | Weight sync |

---

## Best Practices

### 1. Profile Short Runs

```bash
# Use fewer steps for profiling (10-20 steps)
# Warmup: 2-3 steps, then profile
torchrun ... train.py --num_steps=15
```

### 2. Profile After Warmup

```bash
# Skip first 5 seconds (warmup)
$NSYS profile --delay=5 --duration=30 ...
```

### 3. Use NVTX Markers in Your Code

```python
import torch

# Add custom markers
with torch.cuda.nvtx.range("forward_pass"):
    output = model(input)

with torch.cuda.nvtx.range("backward_pass"):
    loss.backward()

with torch.cuda.nvtx.range("optimizer_step"):
    optimizer.step()
```

### 4. Profile Each Rank Separately (Multi-Node)

```bash
# Rank 0
$NSYS profile --output=profile_rank0 ...

# Rank 1
$NSYS profile --output=profile_rank1 ...
```

### 5. Compare Before/After Optimization

```bash
# Before optimization
$NSYS profile --output=baseline ...

# After optimization
$NSYS profile --output=optimized ...

# Compare in GUI side-by-side
```

---

## Troubleshooting

### "Permission denied" Errors

```bash
# Some traces require elevated permissions
sudo $NSYS profile ...

# Or add user to appropriate groups
sudo usermod -a -G video $USER
```

### Large Profile Files

```bash
# Limit duration
$NSYS profile --duration=30 ...

# Reduce trace scope
$NSYS profile --trace=cuda ...  # Only CUDA
```

### Profile Corruption

```bash
# Always use --force-overwrite
$NSYS profile --force-overwrite=true ...
```

### NCCL Not Appearing in Profile

```bash
# Ensure NCCL debug is enabled
export NCCL_DEBUG=INFO

# Profile with full tracing
$NSYS profile --trace=cuda,nvtx,osrt ...
```

---

## Quick Reference Commands

```bash
# Set nsys path
export NSYS=/opt/nvidia/nsight-compute/2023.1.1/host/target-linux-x64/nsys

# Profile DDP training
$NSYS profile --trace=cuda,nvtx,osrt --cuda-memory-usage=true \
    --output=ddp_profile --stats=true \
    torchrun --nproc_per_node=2 train_ddp.py --num_steps=10

# Profile Pipeline training
$NSYS profile --trace=cuda,nvtx,osrt --cuda-memory-usage=true \
    --output=pipeline_profile --stats=true \
    torchrun --nproc_per_node=2 train_pipeline.py --pp_size=2 --num_steps=10

# View statistics from profile
$NSYS stats profile.nsys-rep

# Export CUDA kernel stats to JSON
$NSYS stats --report cuda_gpu_kern_sum --format json \
    --output kernels.json profile.nsys-rep

# List available reports
$NSYS stats --help
```

---

## Example: Analyzing Track A (DDP) Profile

After running:
```bash
$NSYS profile --trace=cuda,nvtx,osrt --cuda-memory-usage=true \
    --output=track_a_ddp --stats=true \
    torchrun --nproc_per_node=2 train_ddp.py
```

Expected NCCL pattern in statistics:
```
CUDA Kernel Statistics:
  Time (%)  Total Time (ns)  Instances    Avg (ns)  Name
     12.5%        3124567        256       12205    ncclDevKernel_AllReduce_Sum_f32_RING_LL
```

In the timeline, you'll see:
1. Forward kernels (GEMM operations)
2. Backward kernels (gradient computation)
3. **ncclAllReduce** (gradient synchronization)
4. Optimizer step

---

## Example: Analyzing Track C (Pipeline) Profile

Expected NCCL pattern:
```
CUDA Kernel Statistics:
  Time (%)  Total Time (ns)  Instances    Avg (ns)  Name
      8.2%        2045678         80       25571    ncclDevKernel_SendRecv
```

In the timeline, you'll see:
1. Stage 0: Forward → Send activation
2. Stage 1: Recv activation → Forward → Loss
3. Stage 1: Backward → Send gradient
4. Stage 0: Recv gradient → Backward

---

## Files Generated by This Benchmark

| Track | Profile File | NCCL Operations |
|-------|--------------|-----------------|
| A (DDP) | `track_a_ddp.nsys-rep` | AllReduce |
| B (Multi-Node DDP) | `track_b_ddp.nsys-rep` | AllReduce |
| C (Pipeline PP=2) | `track_c_pipeline.nsys-rep` | Send/Recv |
| D (Hybrid PP×TP) | `track_d_hybrid.nsys-rep` | AllReduce + Send/Recv |
| E (Pipeline PP=4) | `track_e_pipeline.nsys-rep` | Send/Recv |

---

## Additional Resources

- [Nsight Systems Documentation](https://docs.nvidia.com/nsight-systems/)
- [NCCL Documentation](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/)
- [PyTorch Profiler](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)
- [NVIDIA Developer Blog - Profiling](https://developer.nvidia.com/blog/tag/profiling/)
