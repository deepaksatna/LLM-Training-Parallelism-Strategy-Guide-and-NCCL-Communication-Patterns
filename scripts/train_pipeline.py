#!/usr/bin/env python3
"""
Pipeline Parallelism Training Script
Tracks C and E: PP=2 and PP=4

This script demonstrates stage-wise model partitioning via ncclSend/ncclRecv.
Uses PyTorch's torch.distributed.pipelining API.

Author: Deepak Soni
"""

import os
import sys
import time
import json
import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import autocast, GradScaler

# Pipeline parallelism imports
try:
    from torch.distributed.pipelining import (
        pipe_split,
        pipeline,
        PipelineStage,
        ScheduleGPipe,
        Schedule1F1B,
    )
    PIPELINING_AVAILABLE = True
except ImportError:
    PIPELINING_AVAILABLE = False
    print("Warning: torch.distributed.pipelining not available. Using manual implementation.")

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL DEFINITION (Partitioned for Pipeline Parallelism)
# ═══════════════════════════════════════════════════════════════════════════════

class GPTConfig:
    """GPT model configuration."""
    def __init__(
        self,
        vocab_size: int = 50257,
        n_layers: int = 24,  # More layers for pipeline demo
        n_heads: int = 16,
        d_model: int = 1024,
        d_ff: int = 4096,
        max_seq_len: int = 1024,
        dropout: float = 0.1,
    ):
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_model = d_model
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.dropout = dropout


class TransformerBlock(nn.Module):
    """Single transformer block."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.ln2 = nn.LayerNorm(config.d_model)

        self.attn = nn.MultiheadAttention(
            config.d_model,
            config.n_heads,
            dropout=config.dropout,
            batch_first=True,
        )

        self.ffn = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Linear(config.d_ff, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ln_x = self.ln1(x)
        attn_out, _ = self.attn(ln_x, ln_x, ln_x, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x


class EmbeddingStage(nn.Module):
    """First pipeline stage: embeddings."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        device = input_ids.device
        tok_emb = self.token_emb(input_ids)
        pos_emb = self.pos_emb(torch.arange(T, device=device))
        return tok_emb + pos_emb


class TransformerStage(nn.Module):
    """Middle pipeline stage: transformer blocks."""

    def __init__(self, config: GPTConfig, start_layer: int, end_layer: int):
        super().__init__()
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(start_layer, end_layer)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


class OutputStage(nn.Module):
    """Final pipeline stage: layer norm + LM head."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ln_f(x)
        return self.lm_head(x)


def create_pipeline_stages(
    config: GPTConfig,
    num_stages: int,
    stage_id: int,
    device: torch.device,
) -> nn.Module:
    """Create pipeline stage modules."""
    layers_per_stage = config.n_layers // num_stages

    if num_stages == 2:
        # PP=2: Stage 0 = embedding + first half, Stage 1 = second half + output
        if stage_id == 0:
            return nn.Sequential(
                EmbeddingStage(config),
                TransformerStage(config, 0, config.n_layers // 2),
            ).to(device)
        else:
            return nn.Sequential(
                TransformerStage(config, config.n_layers // 2, config.n_layers),
                OutputStage(config),
            ).to(device)

    elif num_stages == 4:
        # PP=4: Each GPU gets n_layers/4 + (embedding or output for first/last)
        start_layer = stage_id * layers_per_stage
        end_layer = (stage_id + 1) * layers_per_stage

        if stage_id == 0:
            return nn.Sequential(
                EmbeddingStage(config),
                TransformerStage(config, start_layer, end_layer),
            ).to(device)
        elif stage_id == num_stages - 1:
            return nn.Sequential(
                TransformerStage(config, start_layer, end_layer),
                OutputStage(config),
            ).to(device)
        else:
            return TransformerStage(config, start_layer, end_layer).to(device)

    else:
        raise ValueError(f"Unsupported num_stages: {num_stages}")


# ═══════════════════════════════════════════════════════════════════════════════
# MANUAL PIPELINE IMPLEMENTATION (Fallback if pipelining API unavailable)
# ═══════════════════════════════════════════════════════════════════════════════

class ManualPipeline:
    """Manual pipeline parallelism implementation using send/recv."""

    def __init__(
        self,
        stage: nn.Module,
        stage_id: int,
        num_stages: int,
        num_micro_batches: int,
        device: torch.device,
    ):
        self.stage = stage
        self.stage_id = stage_id
        self.num_stages = num_stages
        self.num_micro_batches = num_micro_batches
        self.device = device

        # Determine neighbors
        self.prev_rank = stage_id - 1 if stage_id > 0 else None
        self.next_rank = stage_id + 1 if stage_id < num_stages - 1 else None

    def forward_backward(
        self,
        input_ids: Optional[torch.Tensor],
        labels: Optional[torch.Tensor],
        micro_batch_size: int,
        seq_len: int,
        hidden_size: int,
        vocab_size: int,
    ) -> Tuple[float, Dict[str, float]]:
        """
        1F1B (one forward, one backward) schedule.
        Returns loss and timing metrics.
        """
        losses = []
        timings = {"forward": 0, "backward": 0, "send": 0, "recv": 0}

        # Buffers for activations
        forward_inputs = []  # Store inputs that need gradients (hidden states, not token ids)
        forward_outputs = []
        is_first_stage = self.prev_rank is None

        # Forward passes
        for mb in range(self.num_micro_batches):
            t_start = time.perf_counter()
            rank = dist.get_rank()

            # Receive from previous stage or use input
            if self.prev_rank is not None:
                # Not first stage: receive hidden states (float32 for stability)
                recv_tensor = torch.empty(
                    micro_batch_size, seq_len, hidden_size,
                    device=self.device, dtype=torch.float32
                )
                print(f"[Rank {rank}] MB {mb}: waiting to recv from {self.prev_rank}", flush=True)
                dist.recv(recv_tensor, src=self.prev_rank)
                print(f"[Rank {rank}] MB {mb}: recv complete", flush=True)
                timings["recv"] += time.perf_counter() - t_start
                # Hidden states need gradients for backprop
                x = recv_tensor.requires_grad_(True)
                forward_inputs.append(x)
            else:
                # First stage: use input tokens (Long tensor - no gradients)
                mb_start = mb * micro_batch_size
                mb_end = (mb + 1) * micro_batch_size
                x = input_ids[mb_start:mb_end]
                forward_inputs.append(None)  # No gradient needed for input_ids
                print(f"[Rank {rank}] MB {mb}: using input_ids", flush=True)

            # Forward pass
            t_fwd = time.perf_counter()
            print(f"[Rank {rank}] MB {mb}: starting forward", flush=True)
            out = self.stage(x)  # Use float32 for stability
            print(f"[Rank {rank}] MB {mb}: forward complete, shape={out.shape}", flush=True)
            timings["forward"] += time.perf_counter() - t_fwd

            forward_outputs.append(out)

            # Send to next stage or compute loss
            if self.next_rank is not None:
                t_send = time.perf_counter()
                print(f"[Rank {rank}] MB {mb}: sending to {self.next_rank}", flush=True)
                torch.cuda.synchronize()  # Ensure forward is complete
                dist.send(out.detach().float().contiguous(), dst=self.next_rank)
                print(f"[Rank {rank}] MB {mb}: send complete", flush=True)
                timings["send"] += time.perf_counter() - t_send
            else:
                # Last stage: compute loss
                mb_start = mb * micro_batch_size
                mb_end = (mb + 1) * micro_batch_size
                mb_labels = labels[mb_start:mb_end]
                loss = nn.functional.cross_entropy(
                    out.float().view(-1, vocab_size),
                    mb_labels.view(-1),
                )
                losses.append(loss)

        # Backward passes (reverse order)
        print(f"[Rank {rank}] Starting backward passes", flush=True)
        for mb in reversed(range(self.num_micro_batches)):
            t_bwd = time.perf_counter()

            if self.next_rank is not None:
                # Receive gradient from next stage (float32)
                print(f"[Rank {rank}] BWD MB {mb}: waiting for grad from {self.next_rank}", flush=True)
                grad_tensor = torch.empty(
                    forward_outputs[mb].shape,
                    device=self.device, dtype=torch.float32
                )
                dist.recv(grad_tensor, src=self.next_rank)
                print(f"[Rank {rank}] BWD MB {mb}: recv grad, running backward", flush=True)
                torch.cuda.synchronize()  # Ensure recv complete
                forward_outputs[mb].backward(grad_tensor)
                torch.cuda.synchronize()  # Ensure backward complete
                print(f"[Rank {rank}] BWD MB {mb}: backward complete", flush=True)
            else:
                # Last stage: backward from loss
                loss_val = losses[mb].item()
                print(f"[Rank {rank}] BWD MB {mb}: loss backward (loss={loss_val:.4f})", flush=True)
                if not torch.isnan(losses[mb]) and not torch.isinf(losses[mb]):
                    losses[mb].backward()
                    torch.cuda.synchronize()  # Ensure backward complete
                else:
                    print(f"[Rank {rank}] BWD MB {mb}: WARNING skipping NaN loss!", flush=True)
                print(f"[Rank {rank}] BWD MB {mb}: loss backward complete", flush=True)

            timings["backward"] += time.perf_counter() - t_bwd

            if self.prev_rank is not None:
                # Send gradient to previous stage
                t_send = time.perf_counter()
                print(f"[Rank {rank}] BWD MB {mb}: sending grad to {self.prev_rank}", flush=True)
                if forward_inputs[mb] is not None and forward_inputs[mb].grad is not None:
                    dist.send(forward_inputs[mb].grad.float().contiguous(), dst=self.prev_rank)
                else:
                    # Send zeros if no gradient (shouldn't happen but prevents deadlock)
                    print(f"[Rank {rank}] BWD MB {mb}: WARNING no grad, sending zeros!", flush=True)
                    zero_grad = torch.zeros(
                        micro_batch_size, seq_len, hidden_size,
                        device=self.device, dtype=torch.float32
                    )
                    dist.send(zero_grad, dst=self.prev_rank)
                print(f"[Rank {rank}] BWD MB {mb}: grad sent", flush=True)
                timings["send"] += time.perf_counter() - t_send

        avg_loss = sum(l.item() for l in losses) / len(losses) if losses else 0.0
        return avg_loss, timings


# ═══════════════════════════════════════════════════════════════════════════════
# SYNTHETIC DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class SyntheticDataset(Dataset):
    """Synthetic token dataset for benchmarking."""

    def __init__(self, vocab_size: int, seq_len: int, num_samples: int):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.num_samples = num_samples

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        tokens = torch.randint(0, self.vocab_size, (self.seq_len + 1,))
        return {
            "input_ids": tokens[:-1],
            "labels": tokens[1:],
        }


# ═══════════════════════════════════════════════════════════════════════════════
# METRICS
# ═══════════════════════════════════════════════════════════════════════════════

class PipelineMetrics:
    """Collect pipeline-specific metrics."""

    def __init__(self, output_dir: Path, experiment_name: str, rank: int):
        self.output_dir = output_dir
        self.experiment_name = experiment_name
        self.rank = rank
        self.metrics = []

    def log_step(
        self,
        step: int,
        loss: float,
        tokens_per_sec: float,
        step_time: float,
        forward_time: float,
        backward_time: float,
        comm_time: float,
        bubble_fraction: float,
        memory_allocated: float,
    ):
        self.metrics.append({
            "step": step,
            "loss": loss,
            "tokens_per_sec": tokens_per_sec,
            "step_time_ms": step_time * 1000,
            "forward_time_ms": forward_time * 1000,
            "backward_time_ms": backward_time * 1000,
            "comm_time_ms": comm_time * 1000,
            "bubble_fraction": bubble_fraction,
            "memory_allocated_gb": memory_allocated / 1e9,
        })

    def save(self):
        output_file = self.output_dir / f"{self.experiment_name}_rank{self.rank}_metrics.json"
        with open(output_file, "w") as f:
            json.dump({
                "experiment": self.experiment_name,
                "rank": self.rank,
                "timestamp": datetime.now().isoformat(),
                "metrics": self.metrics,
            }, f, indent=2)
        print(f"[Rank {self.rank}] Metrics saved to {output_file}")


# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════════

def train_pipeline(
    pipeline: ManualPipeline,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    config: GPTConfig,
    args: argparse.Namespace,
    metrics: PipelineMetrics,
):
    """Pipeline parallel training loop."""
    rank = dist.get_rank()
    num_stages = args.pipeline_parallel_size

    for step, batch in enumerate(dataloader):
        if step >= args.max_steps:
            break

        step_start = time.perf_counter()

        # Prepare full batch
        input_ids = batch["input_ids"].to(pipeline.device) if rank == 0 else None
        labels = batch["labels"].to(pipeline.device) if rank == num_stages - 1 else None

        optimizer.zero_grad()

        # Forward-backward with micro-batches
        loss, timings = pipeline.forward_backward(
            input_ids=input_ids,
            labels=labels,
            micro_batch_size=args.micro_batch_size,
            seq_len=args.max_seq_len,
            hidden_size=config.d_model,
            vocab_size=config.vocab_size,
        )

        optimizer.step()

        step_time = time.perf_counter() - step_start

        # Calculate metrics
        total_tokens = args.micro_batch_size * args.num_micro_batches * args.max_seq_len
        tokens_per_sec = total_tokens / step_time

        compute_time = timings["forward"] + timings["backward"]
        comm_time = timings["send"] + timings["recv"]
        bubble_fraction = 1.0 - (compute_time / step_time)

        metrics.log_step(
            step=step,
            loss=loss,
            tokens_per_sec=tokens_per_sec,
            step_time=step_time,
            forward_time=timings["forward"],
            backward_time=timings["backward"],
            comm_time=comm_time,
            bubble_fraction=bubble_fraction,
            memory_allocated=torch.cuda.max_memory_allocated(pipeline.device),
        )

        if step % args.log_interval == 0:
            print(
                f"[Rank {rank}] Step {step:5d} | "
                f"Loss: {loss:.4f} | "
                f"Tok/s: {tokens_per_sec:,.0f} | "
                f"Bubble: {bubble_fraction:.1%} | "
                f"Mem: {torch.cuda.max_memory_allocated(pipeline.device)/1e9:.2f}GB"
            )


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Pipeline Parallel Training Benchmark")

    # Model config
    parser.add_argument("--n_layers", type=int, default=24)
    parser.add_argument("--n_heads", type=int, default=16)
    parser.add_argument("--d_model", type=int, default=1024)
    parser.add_argument("--max_seq_len", type=int, default=1024)

    # Pipeline config
    parser.add_argument("--pipeline_parallel_size", type=int, default=2, choices=[2, 4])
    parser.add_argument("--micro_batch_size", type=int, default=4)
    parser.add_argument("--num_micro_batches", type=int, default=8)

    # Training config
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)

    # Data config
    parser.add_argument("--num_samples", type=int, default=10000)

    # Profiling
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile_start", type=int, default=5)
    parser.add_argument("--profile_steps", type=int, default=10)

    # Output
    parser.add_argument("--experiment", type=str, default="pipeline_benchmark")
    parser.add_argument("--output_dir", type=str, default="/mnt/fss/results")
    parser.add_argument("--log_interval", type=int, default=10)

    args = parser.parse_args()

    # Initialize distributed
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    # Validate configuration
    assert world_size == args.pipeline_parallel_size, \
        f"World size ({world_size}) must equal pipeline_parallel_size ({args.pipeline_parallel_size})"

    if rank == 0:
        print("=" * 70)
        print("PIPELINE PARALLEL TRAINING BENCHMARK")
        print("=" * 70)
        print(f"Pipeline stages: {args.pipeline_parallel_size}")
        print(f"Micro-batch size: {args.micro_batch_size}")
        print(f"Num micro-batches: {args.num_micro_batches}")
        print(f"World size: {world_size}")
        print("=" * 70)

    # Create config
    config = GPTConfig(
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_model=args.d_model,
        max_seq_len=args.max_seq_len,
    )

    # Create pipeline stage for this rank
    stage = create_pipeline_stages(
        config=config,
        num_stages=args.pipeline_parallel_size,
        stage_id=rank,
        device=device,
    )

    num_params = sum(p.numel() for p in stage.parameters())
    print(f"[Rank {rank}] Stage parameters: {num_params:,}")

    # Create manual pipeline
    pipeline_runner = ManualPipeline(
        stage=stage,
        stage_id=rank,
        num_stages=args.pipeline_parallel_size,
        num_micro_batches=args.num_micro_batches,
        device=device,
    )

    # Dataset
    dataset = SyntheticDataset(
        vocab_size=config.vocab_size,
        seq_len=args.max_seq_len,
        num_samples=args.num_samples,
    )

    # Only first and last stages need data
    effective_batch_size = args.micro_batch_size * args.num_micro_batches
    dataloader = DataLoader(
        dataset,
        batch_size=effective_batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )

    # Optimizer
    optimizer = torch.optim.AdamW(stage.parameters(), lr=args.lr)

    # Metrics
    output_dir = Path(args.output_dir) / args.experiment
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = PipelineMetrics(output_dir, args.experiment, rank)

    # Train
    dist.barrier()
    if rank == 0:
        print(f"\nStarting pipeline training for {args.max_steps} steps...")

    train_pipeline(pipeline_runner, dataloader, optimizer, config, args, metrics)

    # Save metrics
    metrics.save()

    dist.destroy_process_group()

    if rank == 0:
        print("\nPipeline training complete!")


if __name__ == "__main__":
    main()
