#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════════
# Track B: Multi-Node DDP (4 GPUs across 2 nodes)
# Author: Deepak Soni
# ═══════════════════════════════════════════════════════════════════════════════
#
# This script runs DDP training across 2 nodes with 4 GPUs total.
# Expected NCCL pattern: ncclAllReduce over network (TCP/IP)
#
# Usage: Run on worker-0:
#   ./run_track_b.sh
#
# This script should be executed from worker-0 pod.
# It will coordinate with worker-1 via the headless service.
#
# ═══════════════════════════════════════════════════════════════════════════════

set -e

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="${RESULTS_DIR:-/mnt/fss/results}"
EXPERIMENT="track_b_multi_node_ddp"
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
echo "Track B: Multi-Node DDP"
echo "═══════════════════════════════════════════════════════════════════════════════"
echo "GPUs: 4 (2 nodes × 2 GPUs)"
echo "Parallelism: Data Parallel (DDP)"
echo "Master: ${MASTER_ADDR}:${MASTER_PORT}"
echo "Node rank: ${NODE_RANK}"
echo "Expected NCCL ops: ncclAllReduce (cross-node)"
echo "Results: ${RESULTS_DIR}/${EXPERIMENT}"
echo "═══════════════════════════════════════════════════════════════════════════════"

# Create results directory
mkdir -p "${RESULTS_DIR}/${EXPERIMENT}"

# Run training with torchrun (multi-node)
torchrun \
    --nnodes=${NNODES} \
    --nproc_per_node=${NPROC_PER_NODE} \
    --node_rank=${NODE_RANK} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    "${SCRIPT_DIR}/train_ddp.py" \
    --n_layers 12 \
    --n_heads 12 \
    --d_model 768 \
    --max_seq_len 1024 \
    --batch_size 4 \
    --max_steps 100 \
    --experiment "${EXPERIMENT}" \
    --output_dir "${RESULTS_DIR}" \
    --log_interval 10 \
    ${PROFILE_FLAG}

echo ""
echo "Track B complete! Results saved to: ${RESULTS_DIR}/${EXPERIMENT}"
echo ""
echo "To analyze NCCL logs:"
echo "  grep -E 'AllReduce|NCCL|Socket' ${RESULTS_DIR}/${EXPERIMENT}/*.log"
