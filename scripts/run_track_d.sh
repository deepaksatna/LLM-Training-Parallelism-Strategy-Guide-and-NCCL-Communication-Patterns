#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════════
# Track D: Hybrid PP=2 × TP=2 (RECOMMENDED SHOWCASE)
# Author: Deepak Soni
# ═══════════════════════════════════════════════════════════════════════════════
#
# This script runs Hybrid Parallelism combining Pipeline and Tensor Parallelism.
#
# GPU Layout:
#   Node 0: GPU 0, GPU 1 → PP Stage 0, TP Group (AllReduce within node)
#   Node 1: GPU 2, GPU 3 → PP Stage 1, TP Group (AllReduce within node)
#
# Communication Pattern:
#   - Within stage (TP): ncclAllReduce for attention/MLP outputs
#   - Between stages (PP): ncclSend/ncclRecv for activations
#
# Usage: Run on worker-0:
#   ./run_track_d.sh
#
# ═══════════════════════════════════════════════════════════════════════════════

set -e

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="${RESULTS_DIR:-/mnt/fss/results}"
EXPERIMENT="track_d_hybrid_pp2_tp2"
PROFILE_FLAG=""

# Cluster configuration
MASTER_ADDR="${MASTER_ADDR:-worker-0.llm-benchmark-svc.llm-benchmark.svc.cluster.local}"
MASTER_PORT="${MASTER_PORT:-29500}"
NNODES="${NNODES:-2}"
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
NODE_RANK="${NODE_RANK:-0}"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --profile)
            PROFILE_FLAG="--profile --profile_start 5 --profile_steps 10"
            shift
            ;;
        --node_rank)
            NODE_RANK="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Source NCCL configuration
if [[ -f "${SCRIPT_DIR}/../configs/nccl_env.sh" ]]; then
    source "${SCRIPT_DIR}/../configs/nccl_env.sh"
fi

echo "═══════════════════════════════════════════════════════════════════════════════"
echo "Track D: Hybrid PP=2 × TP=2 (RECOMMENDED SHOWCASE)"
echo "═══════════════════════════════════════════════════════════════════════════════"
echo ""
echo "GPU Layout:"
echo "  ┌─────────────────────────────┐    ┌─────────────────────────────┐"
echo "  │         Node 0              │    │         Node 1              │"
echo "  │  ┌───────┐    ┌───────┐     │    │  ┌───────┐    ┌───────┐     │"
echo "  │  │ GPU 0 │◄──►│ GPU 1 │     │    │  │ GPU 2 │◄──►│ GPU 3 │     │"
echo "  │  │ TP=0  │    │ TP=1  │     │    │  │ TP=0  │    │ TP=1  │     │"
echo "  │  └───┬───┘    └───┬───┘     │    │  └───┬───┘    └───┬───┘     │"
echo "  │      └──AllReduce─┘         │    │      └──AllReduce─┘         │"
echo "  │         PP Stage 0          │    │         PP Stage 1          │"
echo "  └─────────────┬───────────────┘    └─────────────┬───────────────┘"
echo "                │                                  │"
echo "                └────────── Send/Recv ─────────────┘"
echo ""
echo "Master: ${MASTER_ADDR}:${MASTER_PORT}"
echo "Node rank: ${NODE_RANK}"
echo "Expected NCCL ops:"
echo "  - ncclAllReduce (TP within stage)"
echo "  - ncclSend/ncclRecv (PP between stages)"
echo "Results: ${RESULTS_DIR}/${EXPERIMENT}"
echo "═══════════════════════════════════════════════════════════════════════════════"

# Create results directory
mkdir -p "${RESULTS_DIR}/${EXPERIMENT}"

# Run training with torchrun
torchrun \
    --nnodes=${NNODES} \
    --nproc_per_node=${NPROC_PER_NODE} \
    --node_rank=${NODE_RANK} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    "${SCRIPT_DIR}/train_hybrid.py" \
    --n_layers 12 \
    --n_heads 12 \
    --d_model 768 \
    --d_ff 3072 \
    --max_seq_len 1024 \
    --pp_size 2 \
    --tp_size 2 \
    --batch_size 8 \
    --num_microbatches 4 \
    --max_steps 100 \
    --experiment "${EXPERIMENT}" \
    --output_dir "${RESULTS_DIR}" \
    --log_interval 10

echo ""
echo "Track D complete! Results saved to: ${RESULTS_DIR}/${EXPERIMENT}"
echo ""
echo "To analyze NCCL communication patterns:"
echo "  grep -E 'AllReduce|Send|Recv' ${RESULTS_DIR}/${EXPERIMENT}/*.log"
echo ""
echo "This track demonstrates the recommended hybrid approach for scaling LLMs."
