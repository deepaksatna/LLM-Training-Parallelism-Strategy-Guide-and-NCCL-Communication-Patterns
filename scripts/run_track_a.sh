#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════════
# Track A: Single-Node DDP Baseline (2 GPUs on one node)
# Author: Deepak Soni
# ═══════════════════════════════════════════════════════════════════════════════
#
# This script runs DDP training on a single node with 2 GPUs.
# Expected NCCL pattern: ncclAllReduce over NVLink/PCIe
#
# Usage: ./run_track_a.sh [--profile]
#
# ═══════════════════════════════════════════════════════════════════════════════

set -e

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="${RESULTS_DIR:-/mnt/fss/results}"
EXPERIMENT="track_a_single_node_ddp"
PROFILE_FLAG=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --profile)
            PROFILE_FLAG="--profile --profile_start 5 --profile_steps 10"
            shift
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
echo "Track A: Single-Node DDP Baseline"
echo "═══════════════════════════════════════════════════════════════════════════════"
echo "GPUs: 2 (single node)"
echo "Parallelism: Data Parallel (DDP)"
echo "Expected NCCL ops: ncclAllReduce"
echo "Results: ${RESULTS_DIR}/${EXPERIMENT}"
echo "═══════════════════════════════════════════════════════════════════════════════"

# Create results directory
mkdir -p "${RESULTS_DIR}/${EXPERIMENT}"

# Run training with torchrun (single node, 2 processes)
torchrun \
    --standalone \
    --nproc_per_node=2 \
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
echo "Track A complete! Results saved to: ${RESULTS_DIR}/${EXPERIMENT}"
echo ""
echo "To analyze NCCL logs:"
echo "  grep -E 'AllReduce|NCCL' ${RESULTS_DIR}/${EXPERIMENT}/*.log"
