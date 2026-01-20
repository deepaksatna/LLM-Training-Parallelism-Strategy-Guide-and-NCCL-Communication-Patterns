#!/usr/bin/env python3
"""
DDP (Data Distributed Parallelism) Training Script
Tracks A and B: Single-node and Multi-node DDP

This script demonstrates gradient synchronization via ncclAllReduce.

Author: Deepak Soni
"""

import os
import sys
import time
import json
import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import autocast, GradScaler

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL DEFINITION (Small GPT-style Transformer)
# ═══════════════════════════════════════════════════════════════════════════════

class GPTConfig:
    """GPT model configuration."""
    def __init__(
        self,
        vocab_size: int = 50257,
        n_layers: int = 12,
        n_heads: int = 12,
        d_model: int = 768,
        d_ff: int = 3072,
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
        self.head_dim = d_model // n_heads


class TransformerBlock(nn.Module):
    """Single transformer block with self-attention and FFN."""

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

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Self-attention with residual
        ln_x = self.ln1(x)
        attn_out, _ = self.attn(ln_x, ln_x, ln_x, attn_mask=mask, need_weights=False)
        x = x + attn_out

        # FFN with residual
        x = x + self.ffn(self.ln2(x))
        return x


class GPTModel(nn.Module):
    """GPT-style transformer model."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)

        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])

        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Tie weights
        self.lm_head.weight = self.token_emb.weight

        # Causal mask
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(config.max_seq_len, config.max_seq_len), diagonal=1).bool()
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        device = input_ids.device

        # Embeddings
        tok_emb = self.token_emb(input_ids)
        pos_emb = self.pos_emb(torch.arange(T, device=device))
        x = tok_emb + pos_emb

        # Transformer blocks
        mask = self.causal_mask[:T, :T]
        for block in self.blocks:
            x = block(x, mask)

        # Output
        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits

    def get_num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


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
        # Generate random tokens
        tokens = torch.randint(0, self.vocab_size, (self.seq_len + 1,))
        return {
            "input_ids": tokens[:-1],
            "labels": tokens[1:],
        }


# ═══════════════════════════════════════════════════════════════════════════════
# METRICS COLLECTION
# ═══════════════════════════════════════════════════════════════════════════════

class MetricsCollector:
    """Collect and save training metrics."""

    def __init__(self, output_dir: Path, experiment_name: str, rank: int):
        self.output_dir = output_dir
        self.experiment_name = experiment_name
        self.rank = rank
        self.metrics = []
        self.start_time = time.perf_counter()

    def log_step(
        self,
        step: int,
        loss: float,
        tokens_per_sec: float,
        step_time: float,
        memory_allocated: float,
        memory_reserved: float,
    ):
        self.metrics.append({
            "step": step,
            "loss": loss,
            "tokens_per_sec": tokens_per_sec,
            "step_time_ms": step_time * 1000,
            "memory_allocated_gb": memory_allocated / 1e9,
            "memory_reserved_gb": memory_reserved / 1e9,
            "elapsed_time": time.perf_counter() - self.start_time,
        })

    def save(self):
        if self.rank != 0:
            return

        output_file = self.output_dir / f"{self.experiment_name}_metrics.json"
        with open(output_file, "w") as f:
            json.dump({
                "experiment": self.experiment_name,
                "timestamp": datetime.now().isoformat(),
                "metrics": self.metrics,
            }, f, indent=2)
        print(f"Metrics saved to {output_file}")


# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════════

def train(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    config: GPTConfig,
    args: argparse.Namespace,
    metrics: MetricsCollector,
):
    """Training loop with metrics collection."""
    model.train()
    rank = dist.get_rank() if dist.is_initialized() else 0

    # Profiling range
    profile_start = args.profile_start if args.profile else -1
    profile_end = args.profile_start + args.profile_steps if args.profile else -1

    for step, batch in enumerate(dataloader):
        if step >= args.max_steps:
            break

        # Start profiling range
        if step == profile_start:
            torch.cuda.cudart().cudaProfilerStart()
            if rank == 0:
                print(f"[PROFILER] Started at step {step}")

        step_start = time.perf_counter()

        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        # Forward pass with AMP
        with autocast(dtype=torch.bfloat16 if args.dtype == "bfloat16" else torch.float16):
            logits = model(input_ids)
            loss = nn.functional.cross_entropy(
                logits.view(-1, config.vocab_size),
                labels.view(-1),
            )

        # Backward pass
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        step_time = time.perf_counter() - step_start

        # Calculate metrics
        tokens_processed = input_ids.numel()
        if dist.is_initialized():
            tokens_tensor = torch.tensor([tokens_processed], device=device)
            dist.all_reduce(tokens_tensor, op=dist.ReduceOp.SUM)
            tokens_processed = tokens_tensor.item()

        tokens_per_sec = tokens_processed / step_time

        # Log metrics
        metrics.log_step(
            step=step,
            loss=loss.item(),
            tokens_per_sec=tokens_per_sec,
            step_time=step_time,
            memory_allocated=torch.cuda.max_memory_allocated(device),
            memory_reserved=torch.cuda.max_memory_reserved(device),
        )

        if rank == 0 and step % args.log_interval == 0:
            print(
                f"Step {step:5d} | "
                f"Loss: {loss.item():.4f} | "
                f"Tokens/sec: {tokens_per_sec:,.0f} | "
                f"Step time: {step_time*1000:.1f}ms | "
                f"Memory: {torch.cuda.max_memory_allocated(device)/1e9:.2f}GB"
            )

        # End profiling range
        if step == profile_end - 1:
            torch.cuda.cudart().cudaProfilerStop()
            if rank == 0:
                print(f"[PROFILER] Stopped at step {step}")

    return metrics


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def setup_distributed():
    """Initialize distributed training."""
    if "RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank = 0
        world_size = 1
        local_rank = 0

    return rank, world_size, local_rank


def main():
    parser = argparse.ArgumentParser(description="DDP Training Benchmark")

    # Model config
    parser.add_argument("--n_layers", type=int, default=12)
    parser.add_argument("--n_heads", type=int, default=12)
    parser.add_argument("--d_model", type=int, default=768)
    parser.add_argument("--max_seq_len", type=int, default=1024)

    # Training config
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16"])

    # Data config
    parser.add_argument("--num_samples", type=int, default=10000)

    # Profiling
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile_start", type=int, default=5)
    parser.add_argument("--profile_steps", type=int, default=10)

    # Output
    parser.add_argument("--experiment", type=str, default="ddp_benchmark")
    parser.add_argument("--output_dir", type=str, default="/mnt/fss/results")
    parser.add_argument("--log_interval", type=int, default=10)

    args = parser.parse_args()

    # Setup distributed
    rank, world_size, local_rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    if rank == 0:
        print("=" * 70)
        print("DDP TRAINING BENCHMARK")
        print("=" * 70)
        print(f"World size: {world_size}")
        print(f"Device: {device}")
        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA: {torch.version.cuda}")
        print("=" * 70)

    # Create model config
    config = GPTConfig(
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_model=args.d_model,
        max_seq_len=args.max_seq_len,
    )

    # Create model
    model = GPTModel(config).to(device)

    if rank == 0:
        print(f"Model parameters: {model.get_num_params():,}")

    # Wrap with DDP
    if dist.is_initialized():
        model = DDP(model, device_ids=[local_rank])

    # Create dataset and dataloader
    dataset = SyntheticDataset(
        vocab_size=config.vocab_size,
        seq_len=args.max_seq_len,
        num_samples=args.num_samples,
    )

    sampler = torch.utils.data.distributed.DistributedSampler(
        dataset, num_replicas=world_size, rank=rank
    ) if dist.is_initialized() else None

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=2,
        pin_memory=True,
    )

    # Optimizer and scaler
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = GradScaler()

    # Metrics collector
    output_dir = Path(args.output_dir) / args.experiment
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = MetricsCollector(output_dir, args.experiment, rank)

    # Train
    if rank == 0:
        print(f"\nStarting training for {args.max_steps} steps...")

    metrics = train(model, dataloader, optimizer, scaler, device, config, args, metrics)

    # Save metrics
    metrics.save()

    # Cleanup
    if dist.is_initialized():
        dist.destroy_process_group()

    if rank == 0:
        print("\nTraining complete!")


if __name__ == "__main__":
    main()
