#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════════
# Track E: Pipeline Parallelism PP=4 (Each GPU is a Stage)
# Author: Deepak Soni
# ═══════════════════════════════════════════════════════════════════════════════
#
# This script runs Pipeline Parallel training with 4 stages (one per GPU).
# This configuration maximizes pipeline depth to demonstrate bubble effects.
#
# GPU Layout:
#   GPU 0 (Node 0): Stage 0 - Embedding + Layers 0-2
#   GPU 1 (Node 0): Stage 1 - Layers 3-5
#   GPU 2 (Node 1): Stage 2 - Layers 6-8
#   GPU 3 (Node 1): Stage 3 - Layers 9-11 + LM Head
#
# Expected: Higher bubble fraction due to deeper pipeline
#
# Usage: Run on worker-0:
#   ./run_track_e.sh
#
# ═══════════════════════════════════════════════════════════════════════════════

set -e

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="${RESULTS_DIR:-/mnt/fss/results}"
EXPERIMENT="track_e_pipeline_pp4"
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
echo "Track E: Pipeline Parallelism PP=4 (Deep Pipeline)"
echo "═══════════════════════════════════════════════════════════════════════════════"
echo ""
echo "Pipeline Layout:"
echo "  ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐"
echo "  │ Stage 0 │───►│ Stage 1 │───►│ Stage 2 │───►│ Stage 3 │"
echo "  │  GPU 0  │    │  GPU 1  │    │  GPU 2  │    │  GPU 3  │"
echo "  │ Node 0  │    │ Node 0  │    │ Node 1  │    │ Node 1  │"
echo "  └─────────┘    └─────────┘    └─────────┘    └─────────┘"
echo "   Embed+L0-2     L3-5           L6-8          L9-11+Head"
echo ""
echo "Master: ${MASTER_ADDR}:${MASTER_PORT}"
echo "Node rank: ${NODE_RANK}"
echo "Expected: Higher bubble fraction than PP=2"
echo "Expected NCCL ops: ncclSend/ncclRecv (sequential)"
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
    "${SCRIPT_DIR}/train_pipeline.py" \
    --n_layers 12 \
    --n_heads 12 \
    --d_model 768 \
    --max_seq_len 1024 \
    --batch_size 16 \
    --num_microbatches 8 \
    --pp_size 4 \
    --max_steps 100 \
    --experiment "${EXPERIMENT}" \
    --output_dir "${RESULTS_DIR}" \
    --log_interval 10 \
    ${PROFILE_FLAG}

echo ""
echo "Track E complete! Results saved to: ${RESULTS_DIR}/${EXPERIMENT}"
echo ""
echo "Compare bubble fraction with Track C (PP=2):"
echo "  Track C: cat ${RESULTS_DIR}/track_c_pipeline_pp2/*_metrics.json | jq '.metrics[-1].bubble_fraction'"
echo "  Track E: cat ${RESULTS_DIR}/track_e_pipeline_pp4/*_metrics.json | jq '.metrics[-1].bubble_fraction'"
echo ""
echo "Expected: Track E bubble_fraction > Track C bubble_fraction"
