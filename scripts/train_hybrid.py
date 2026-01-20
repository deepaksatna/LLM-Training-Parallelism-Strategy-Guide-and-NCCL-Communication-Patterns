#!/usr/bin/env python3
"""
Hybrid Parallelism Training Script
Track D: PP=2 × TP=2 (Pipeline + Tensor Parallelism)

This script demonstrates combined parallelism strategies:
- Pipeline Parallelism across nodes (ncclSend/ncclRecv)
- Tensor Parallelism within nodes (ncclAllReduce/ncclAllGather)

GPU Layout (4 GPUs total):
  Node 0: GPU 0, GPU 1 → PP Stage 0, TP Group 0
  Node 1: GPU 2, GPU 3 → PP Stage 1, TP Group 1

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
import torch.nn.functional as F
import torch.distributed as dist
from torch.cuda.amp import autocast

# ═══════════════════════════════════════════════════════════════════════════════
# PROCESS GROUP MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════════

class ParallelismConfig:
    """Configuration for hybrid parallelism."""

    def __init__(
        self,
        pp_size: int = 2,
        tp_size: int = 2,
        world_size: int = 4,
        rank: int = 0,
        local_rank: int = 0,
    ):
        self.pp_size = pp_size
        self.tp_size = tp_size
        self.world_size = world_size
        self.rank = rank
        self.local_rank = local_rank

        # Derived values
        self.pp_rank = rank // tp_size  # Pipeline stage (0 or 1)
        self.tp_rank = rank % tp_size   # Tensor parallel rank within stage

        # Validate configuration
        assert world_size == pp_size * tp_size, \
            f"world_size ({world_size}) must equal pp_size ({pp_size}) × tp_size ({tp_size})"

    def __repr__(self):
        return (
            f"ParallelismConfig(rank={self.rank}, pp_rank={self.pp_rank}, "
            f"tp_rank={self.tp_rank}, pp_size={self.pp_size}, tp_size={self.tp_size})"
        )


class ProcessGroupManager:
    """Manages process groups for hybrid parallelism."""

    def __init__(self, config: ParallelismConfig):
        self.config = config
        self.tp_group = None
        self.pp_group = None
        self._setup_process_groups()

    def _setup_process_groups(self):
        """Create TP and PP process groups."""
        # Tensor Parallel groups (within each pipeline stage)
        # Stage 0: [0, 1], Stage 1: [2, 3]
        for pp_stage in range(self.config.pp_size):
            ranks = list(range(
                pp_stage * self.config.tp_size,
                (pp_stage + 1) * self.config.tp_size
            ))
            group = dist.new_group(ranks)
            if self.config.pp_rank == pp_stage:
                self.tp_group = group
                if self.config.rank == ranks[0]:
                    print(f"[HYBRID] TP Group for Stage {pp_stage}: {ranks}")

        # Pipeline Parallel groups (across stages, same TP position)
        # TP rank 0: [0, 2], TP rank 1: [1, 3]
        for tp_pos in range(self.config.tp_size):
            ranks = [tp_pos + pp_stage * self.config.tp_size
                    for pp_stage in range(self.config.pp_size)]
            group = dist.new_group(ranks)
            if self.config.tp_rank == tp_pos:
                self.pp_group = group
                if self.config.rank == ranks[0]:
                    print(f"[HYBRID] PP Group for TP position {tp_pos}: {ranks}")

    def get_pp_src_rank(self) -> Optional[int]:
        """Get the source rank for pipeline recv (previous stage, same TP pos)."""
        if self.config.pp_rank == 0:
            return None  # First stage has no source
        return (self.config.pp_rank - 1) * self.config.tp_size + self.config.tp_rank

    def get_pp_dst_rank(self) -> Optional[int]:
        """Get the destination rank for pipeline send (next stage, same TP pos)."""
        if self.config.pp_rank == self.config.pp_size - 1:
            return None  # Last stage has no destination
        return (self.config.pp_rank + 1) * self.config.tp_size + self.config.tp_rank


# ═══════════════════════════════════════════════════════════════════════════════
# TENSOR PARALLEL LAYERS
# ═══════════════════════════════════════════════════════════════════════════════

class ColumnParallelLinear(nn.Module):
    """
    Linear layer with column parallelism.
    Splits weight matrix along output dimension.

    Y = XW where W is [in_features, out_features]
    Each TP rank holds W[:, out_features//tp_size * tp_rank : out_features//tp_size * (tp_rank+1)]
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        tp_group: dist.ProcessGroup,
        tp_size: int,
        bias: bool = True,
    ):
        super().__init__()
        self.tp_group = tp_group
        self.tp_size = tp_size

        assert out_features % tp_size == 0, \
            f"out_features ({out_features}) must be divisible by tp_size ({tp_size})"

        self.out_features_per_rank = out_features // tp_size
        self.linear = nn.Linear(in_features, self.out_features_per_rank, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Local computation (no communication needed in forward)
        return self.linear(x)


class RowParallelLinear(nn.Module):
    """
    Linear layer with row parallelism.
    Splits weight matrix along input dimension.
    Requires AllReduce after forward pass.

    Y = XW where W is [in_features, out_features]
    Each TP rank holds W[in_features//tp_size * tp_rank : in_features//tp_size * (tp_rank+1), :]
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        tp_group: dist.ProcessGroup,
        tp_size: int,
        bias: bool = True,
    ):
        super().__init__()
        self.tp_group = tp_group
        self.tp_size = tp_size

        assert in_features % tp_size == 0, \
            f"in_features ({in_features}) must be divisible by tp_size ({tp_size})"

        self.in_features_per_rank = in_features // tp_size
        self.linear = nn.Linear(self.in_features_per_rank, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Local computation
        output = self.linear(x)

        # AllReduce to sum partial results (ncclAllReduce)
        dist.all_reduce(output, op=dist.ReduceOp.SUM, group=self.tp_group)
        return output


class TensorParallelAttention(nn.Module):
    """
    Multi-head attention with tensor parallelism.

    Q, K, V projections use ColumnParallelLinear (split heads)
    Output projection uses RowParallelLinear (AllReduce)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        tp_group: dist.ProcessGroup,
        tp_size: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.tp_group = tp_group
        self.tp_size = tp_size

        assert n_heads % tp_size == 0, \
            f"n_heads ({n_heads}) must be divisible by tp_size ({tp_size})"

        self.heads_per_rank = n_heads // tp_size
        self.head_dim = d_model // n_heads

        # Q, K, V projections (column parallel)
        self.qkv = ColumnParallelLinear(
            d_model, 3 * d_model, tp_group, tp_size, bias=True
        )

        # Output projection (row parallel)
        self.out_proj = RowParallelLinear(
            d_model, d_model, tp_group, tp_size, bias=True
        )

        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        B, T, _ = x.shape

        # QKV projection (local, no communication)
        qkv = self.qkv(x)  # [B, T, 3 * d_model // tp_size]
        qkv = qkv.reshape(B, T, 3, self.heads_per_rank, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, heads, T, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if mask is not None:
            attn = attn.masked_fill(mask[:T, :T], float('-inf'))
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Combine heads
        out = (attn @ v).transpose(1, 2).reshape(B, T, -1)

        # Output projection (AllReduce happens inside)
        out = self.out_proj(out)
        return out


class TensorParallelMLP(nn.Module):
    """
    MLP with tensor parallelism.

    First linear uses ColumnParallel (split FFN dimension)
    Second linear uses RowParallel (AllReduce)
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        tp_group: dist.ProcessGroup,
        tp_size: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.fc1 = ColumnParallelLinear(d_model, d_ff, tp_group, tp_size)
        self.fc2 = RowParallelLinear(d_ff, d_model, tp_group, tp_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)  # AllReduce happens here
        x = self.dropout(x)
        return x


class TensorParallelTransformerBlock(nn.Module):
    """Transformer block with tensor parallelism."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        tp_group: dist.ProcessGroup,
        tp_size: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

        self.attn = TensorParallelAttention(
            d_model, n_heads, tp_group, tp_size, dropout
        )
        self.mlp = TensorParallelMLP(
            d_model, d_ff, tp_group, tp_size, dropout
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), mask)
        x = x + self.mlp(self.ln2(x))
        return x


# ═══════════════════════════════════════════════════════════════════════════════
# PIPELINE STAGES WITH TENSOR PARALLELISM
# ═══════════════════════════════════════════════════════════════════════════════

class HybridStage0(nn.Module):
    """
    First pipeline stage with tensor parallelism.
    Contains: Embedding + first half of transformer blocks
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        max_seq_len: int,
        tp_group: dist.ProcessGroup,
        tp_size: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model

        # Embeddings (replicated across TP ranks)
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)

        # First half of transformer blocks (with TP)
        self.blocks = nn.ModuleList([
            TensorParallelTransformerBlock(
                d_model, n_heads, d_ff, tp_group, tp_size, dropout
            )
            for _ in range(n_layers // 2)
        ])

        # Causal mask
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1).bool()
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

        return x  # Hidden states to send to next stage


class HybridStage1(nn.Module):
    """
    Second pipeline stage with tensor parallelism.
    Contains: second half of transformer blocks + LM head
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        max_seq_len: int,
        tp_group: dist.ProcessGroup,
        tp_size: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size

        # Second half of transformer blocks (with TP)
        self.blocks = nn.ModuleList([
            TensorParallelTransformerBlock(
                d_model, n_heads, d_ff, tp_group, tp_size, dropout
            )
            for _ in range(n_layers // 2)
        ])

        # Final layer norm and LM head (replicated)
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Causal mask
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1).bool()
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        T = hidden_states.shape[1]

        # Transformer blocks
        mask = self.causal_mask[:T, :T]
        for block in self.blocks:
            hidden_states = block(hidden_states, mask)

        # Output
        hidden_states = self.ln_f(hidden_states)
        logits = self.lm_head(hidden_states)
        return logits


# ═══════════════════════════════════════════════════════════════════════════════
# HYBRID PIPELINE EXECUTOR
# ═══════════════════════════════════════════════════════════════════════════════

class HybridPipeline:
    """
    Executes hybrid PP×TP training with 1F1B schedule.

    Communication patterns:
    - TP: ncclAllReduce within each stage (Row parallel outputs)
    - PP: ncclSend/ncclRecv between stages (activations)
    """

    def __init__(
        self,
        stage: nn.Module,
        config: ParallelismConfig,
        pg_manager: ProcessGroupManager,
        device: torch.device,
        num_microbatches: int = 4,
    ):
        self.stage = stage
        self.config = config
        self.pg_manager = pg_manager
        self.device = device
        self.num_microbatches = num_microbatches

        self.is_first_stage = config.pp_rank == 0
        self.is_last_stage = config.pp_rank == config.pp_size - 1

        # Communication ranks
        self.prev_rank = pg_manager.get_pp_src_rank()
        self.next_rank = pg_manager.get_pp_dst_rank()

        # Tracking
        self.comm_time = 0.0
        self.compute_time = 0.0

    def _send(self, tensor: torch.Tensor, dst: int):
        """Send tensor to destination rank (ncclSend)."""
        start = time.perf_counter()
        dist.send(tensor.contiguous(), dst)
        self.comm_time += time.perf_counter() - start

    def _recv(self, tensor: torch.Tensor, src: int):
        """Receive tensor from source rank (ncclRecv)."""
        start = time.perf_counter()
        dist.recv(tensor, src)
        self.comm_time += time.perf_counter() - start

    def forward_backward_step(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        hidden_shape: Tuple[int, ...],
    ) -> Tuple[Optional[torch.Tensor], float]:
        """
        Execute forward and backward passes with pipeline parallelism.
        Uses simplified 1F1B schedule.
        """
        self.comm_time = 0.0
        self.compute_time = 0.0

        batch_size = input_ids.shape[0]
        micro_batch_size = batch_size // self.num_microbatches

        # Storage for micro-batch activations and losses
        input_microbatches = []
        output_microbatches = []
        losses = []

        total_loss = 0.0

        # ═══════════════════════════════════════════════════════════════
        # FORWARD PASS (all micro-batches)
        # ═══════════════════════════════════════════════════════════════
        for mb_idx in range(self.num_microbatches):
            start_idx = mb_idx * micro_batch_size
            end_idx = start_idx + micro_batch_size

            compute_start = time.perf_counter()

            if self.is_first_stage:
                # First stage: use input tokens
                mb_input = input_ids[start_idx:end_idx]
                output = self.stage(mb_input)  # Use float32 for stability
            else:
                # Other stages: receive from previous stage (float32)
                recv_buffer = torch.zeros(
                    micro_batch_size, *hidden_shape[1:],
                    dtype=torch.float32, device=self.device
                )
                self._recv(recv_buffer, self.prev_rank)
                recv_buffer.requires_grad_(True)

                output = self.stage(recv_buffer)  # Use float32 for stability

                input_microbatches.append(recv_buffer)

            self.compute_time += time.perf_counter() - compute_start

            if self.is_last_stage:
                # Last stage: compute loss
                mb_labels = labels[start_idx:end_idx]
                loss = F.cross_entropy(
                    output.float().view(-1, output.shape[-1]),
                    mb_labels.view(-1)
                )
                losses.append(loss)
                total_loss += loss.item()
                output_microbatches.append(output)
            else:
                # Send to next stage (float32)
                torch.cuda.synchronize()
                self._send(output.detach().float(), self.next_rank)
                output_microbatches.append(output)

        # ═══════════════════════════════════════════════════════════════
        # BACKWARD PASS (all micro-batches)
        # ═══════════════════════════════════════════════════════════════
        for mb_idx in range(self.num_microbatches):
            compute_start = time.perf_counter()

            if self.is_last_stage:
                # Last stage: backward from loss
                if not torch.isnan(losses[mb_idx]) and not torch.isinf(losses[mb_idx]):
                    losses[mb_idx].backward()
                torch.cuda.synchronize()
            else:
                # Other stages: receive gradient from next stage (float32)
                grad_buffer = torch.zeros(
                    output_microbatches[mb_idx].shape,
                    dtype=torch.float32, device=self.device
                )
                self._recv(grad_buffer, self.next_rank)

                # Backward through this stage
                torch.cuda.synchronize()
                output_microbatches[mb_idx].backward(grad_buffer)
                torch.cuda.synchronize()

            self.compute_time += time.perf_counter() - compute_start

            if not self.is_first_stage:
                # Send gradient to previous stage (float32)
                if input_microbatches[mb_idx].grad is not None:
                    self._send(input_microbatches[mb_idx].grad.float(), self.prev_rank)
                else:
                    # Send zeros if no gradient
                    zero_grad = torch.zeros_like(input_microbatches[mb_idx])
                    self._send(zero_grad, self.prev_rank)

        avg_loss = total_loss / self.num_microbatches if self.is_last_stage else None
        return avg_loss, self.comm_time


# ═══════════════════════════════════════════════════════════════════════════════
# SYNTHETIC DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class SyntheticDataset(torch.utils.data.Dataset):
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
# METRICS COLLECTION
# ═══════════════════════════════════════════════════════════════════════════════

class HybridMetricsCollector:
    """Collect metrics for hybrid parallelism training."""

    def __init__(self, output_dir: Path, experiment_name: str, config: ParallelismConfig):
        self.output_dir = output_dir
        self.experiment_name = experiment_name
        self.config = config
        self.metrics = []
        self.start_time = time.perf_counter()

    def log_step(
        self,
        step: int,
        loss: Optional[float],
        tokens_per_sec: float,
        step_time: float,
        comm_time: float,
        memory_allocated: float,
    ):
        self.metrics.append({
            "step": step,
            "loss": loss,
            "tokens_per_sec": tokens_per_sec,
            "step_time_ms": step_time * 1000,
            "comm_time_ms": comm_time * 1000,
            "comm_fraction": comm_time / step_time if step_time > 0 else 0,
            "memory_allocated_gb": memory_allocated / 1e9,
            "elapsed_time": time.perf_counter() - self.start_time,
        })

    def save(self):
        if self.config.rank != 0:
            return

        output_file = self.output_dir / f"{self.experiment_name}_metrics.json"
        with open(output_file, "w") as f:
            json.dump({
                "experiment": self.experiment_name,
                "parallelism": {
                    "pp_size": self.config.pp_size,
                    "tp_size": self.config.tp_size,
                    "world_size": self.config.world_size,
                },
                "timestamp": datetime.now().isoformat(),
                "metrics": self.metrics,
            }, f, indent=2)
        print(f"Metrics saved to {output_file}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════════

def train(
    pipeline: HybridPipeline,
    dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    config: ParallelismConfig,
    args: argparse.Namespace,
    metrics: HybridMetricsCollector,
    hidden_shape: Tuple[int, ...],
):
    """Training loop for hybrid parallelism."""
    pipeline.stage.train()

    for step, batch in enumerate(dataloader):
        if step >= args.max_steps:
            break

        step_start = time.perf_counter()

        input_ids = batch["input_ids"].to(pipeline.device)
        labels = batch["labels"].to(pipeline.device)

        optimizer.zero_grad()

        # Forward-backward with pipeline
        loss, comm_time = pipeline.forward_backward_step(
            input_ids, labels, hidden_shape
        )

        # Optimizer step (no GradScaler - pipeline backward is manual)
        optimizer.step()

        step_time = time.perf_counter() - step_start

        # Calculate throughput
        tokens_processed = input_ids.numel()
        tokens_tensor = torch.tensor([tokens_processed], device=pipeline.device)
        dist.all_reduce(tokens_tensor, op=dist.ReduceOp.SUM)
        tokens_per_sec = tokens_tensor.item() / step_time

        # Collect loss from last stage
        if loss is not None:
            loss_tensor = torch.tensor([loss], device=pipeline.device)
        else:
            loss_tensor = torch.tensor([0.0], device=pipeline.device)
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
        avg_loss = loss_tensor.item() / config.tp_size  # Only last stage contributes

        metrics.log_step(
            step=step,
            loss=avg_loss if config.pp_rank == config.pp_size - 1 else None,
            tokens_per_sec=tokens_per_sec,
            step_time=step_time,
            comm_time=comm_time,
            memory_allocated=torch.cuda.max_memory_allocated(pipeline.device),
        )

        if config.rank == 0 and step % args.log_interval == 0:
            print(
                f"Step {step:5d} | "
                f"Loss: {avg_loss:.4f} | "
                f"Tokens/sec: {tokens_per_sec:,.0f} | "
                f"Step: {step_time*1000:.1f}ms | "
                f"Comm: {comm_time*1000:.1f}ms ({comm_time/step_time*100:.1f}%)"
            )


def main():
    parser = argparse.ArgumentParser(description="Hybrid PP×TP Training Benchmark")

    # Model config
    parser.add_argument("--vocab_size", type=int, default=50257)
    parser.add_argument("--n_layers", type=int, default=12)
    parser.add_argument("--n_heads", type=int, default=12)
    parser.add_argument("--d_model", type=int, default=768)
    parser.add_argument("--d_ff", type=int, default=3072)
    parser.add_argument("--max_seq_len", type=int, default=1024)

    # Parallelism config
    parser.add_argument("--pp_size", type=int, default=2)
    parser.add_argument("--tp_size", type=int, default=2)

    # Training config
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_microbatches", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)

    # Data config
    parser.add_argument("--num_samples", type=int, default=10000)

    # Output
    parser.add_argument("--experiment", type=str, default="hybrid_pp2_tp2")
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

    # Create parallelism configuration
    config = ParallelismConfig(
        pp_size=args.pp_size,
        tp_size=args.tp_size,
        world_size=world_size,
        rank=rank,
        local_rank=local_rank,
    )

    if rank == 0:
        print("=" * 70)
        print("HYBRID PP×TP TRAINING BENCHMARK")
        print("=" * 70)
        print(f"World size: {world_size}")
        print(f"PP size: {args.pp_size}, TP size: {args.tp_size}")
        print(f"Configuration: {config}")
        print("=" * 70)

    dist.barrier()
    print(f"[Rank {rank}] {config}")
    dist.barrier()

    # Create process groups
    pg_manager = ProcessGroupManager(config)

    # Create stage based on pipeline rank
    if config.pp_rank == 0:
        stage = HybridStage0(
            vocab_size=args.vocab_size,
            d_model=args.d_model,
            n_heads=args.n_heads,
            d_ff=args.d_ff,
            n_layers=args.n_layers,
            max_seq_len=args.max_seq_len,
            tp_group=pg_manager.tp_group,
            tp_size=args.tp_size,
        ).to(device)
    else:
        stage = HybridStage1(
            vocab_size=args.vocab_size,
            d_model=args.d_model,
            n_heads=args.n_heads,
            d_ff=args.d_ff,
            n_layers=args.n_layers,
            max_seq_len=args.max_seq_len,
            tp_group=pg_manager.tp_group,
            tp_size=args.tp_size,
        ).to(device)

    if rank == 0:
        total_params = sum(p.numel() for p in stage.parameters())
        print(f"Stage parameters: {total_params:,}")

    # Create pipeline executor
    pipeline = HybridPipeline(
        stage=stage,
        config=config,
        pg_manager=pg_manager,
        device=device,
        num_microbatches=args.num_microbatches,
    )

    # Hidden shape for communication
    micro_batch_size = args.batch_size // args.num_microbatches
    hidden_shape = (micro_batch_size, args.max_seq_len, args.d_model)

    # Dataset and dataloader
    dataset = SyntheticDataset(
        vocab_size=args.vocab_size,
        seq_len=args.max_seq_len,
        num_samples=args.num_samples,
    )

    # Each TP group processes same data, different PP stages process different batches
    sampler = torch.utils.data.distributed.DistributedSampler(
        dataset,
        num_replicas=config.pp_size,  # Sample across PP stages
        rank=config.pp_rank,
    )

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=2,
        pin_memory=True,
    )

    # Optimizer (no GradScaler - pipeline backward is manual)
    optimizer = torch.optim.AdamW(stage.parameters(), lr=args.lr)

    # Metrics
    output_dir = Path(args.output_dir) / args.experiment
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = HybridMetricsCollector(output_dir, args.experiment, config)

    # Train
    if rank == 0:
        print(f"\nStarting training for {args.max_steps} steps...")

    train(pipeline, dataloader, optimizer, config, args, metrics, hidden_shape)

    metrics.save()

    dist.destroy_process_group()

    if rank == 0:
        print("\nTraining complete!")


if __name__ == "__main__":
    main()
