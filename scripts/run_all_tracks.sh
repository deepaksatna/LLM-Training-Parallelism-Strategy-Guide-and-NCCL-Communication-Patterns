#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════════
# Run All Benchmark Tracks
# Author: Deepak Soni
# ═══════════════════════════════════════════════════════════════════════════════
#
# This script orchestrates running all benchmark tracks and collecting results.
# It should be executed from worker-0 pod.
#
# Usage:
#   ./run_all_tracks.sh           # Run all tracks sequentially
#   ./run_all_tracks.sh --quick   # Run with fewer steps (for testing)
#
# Prerequisites:
#   - Both worker pods must be running
#   - NCCL environment must be configured
#   - FSS must be mounted at /mnt/fss
#
# ═══════════════════════════════════════════════════════════════════════════════

set -e

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"
RESULTS_DIR="${RESULTS_DIR:-/mnt/fss/results}"
LOG_DIR="${LOG_DIR:-/mnt/fss/logs}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# Parse arguments
QUICK_MODE=false
TRACKS_TO_RUN="a b c d e"

while [[ $# -gt 0 ]]; do
    case $1 in
        --quick)
            QUICK_MODE=true
            shift
            ;;
        --tracks)
            TRACKS_TO_RUN="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--quick] [--tracks 'a b c d e']"
            exit 1
            ;;
    esac
done

# Create directories
mkdir -p "${RESULTS_DIR}"
mkdir -p "${LOG_DIR}"

# Export for child scripts
export RESULTS_DIR
export LOG_DIR

echo "═══════════════════════════════════════════════════════════════════════════════"
echo "LLM TRAINING PARALLELISM BENCHMARK"
echo "═══════════════════════════════════════════════════════════════════════════════"
echo "Timestamp: ${TIMESTAMP}"
echo "Results:   ${RESULTS_DIR}"
echo "Logs:      ${LOG_DIR}"
echo "Quick Mode: ${QUICK_MODE}"
echo "Tracks:    ${TRACKS_TO_RUN}"
echo "═══════════════════════════════════════════════════════════════════════════════"
echo ""

# Source NCCL configuration
if [[ -f "${PROJECT_DIR}/configs/nccl_env.sh" ]]; then
    echo "Loading NCCL configuration..."
    source "${PROJECT_DIR}/configs/nccl_env.sh"
fi

# Check prerequisites
echo ""
echo "Checking prerequisites..."

# Check GPU availability
if ! nvidia-smi &> /dev/null; then
    echo "ERROR: nvidia-smi not available. Are GPUs accessible?"
    exit 1
fi
echo "✓ GPUs available:"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# Check worker connectivity (for multi-node tracks)
echo ""
echo "Checking worker connectivity..."
WORKER_0="worker-0.llm-benchmark-svc.llm-benchmark.svc.cluster.local"
WORKER_1="worker-1.llm-benchmark-svc.llm-benchmark.svc.cluster.local"

if ping -c 1 "${WORKER_0}" &> /dev/null; then
    echo "✓ worker-0 reachable"
else
    echo "WARNING: worker-0 not reachable (OK if running single-node only)"
fi

if ping -c 1 "${WORKER_1}" &> /dev/null; then
    echo "✓ worker-1 reachable"
else
    echo "WARNING: worker-1 not reachable (multi-node tracks may fail)"
fi

# Modify scripts for quick mode if needed
if [[ "${QUICK_MODE}" == "true" ]]; then
    echo ""
    echo "Quick mode: Using reduced step count (20 steps)"
    export MAX_STEPS=20
fi

# Function to run a track
run_track() {
    local track="$1"
    local script="${SCRIPT_DIR}/run_track_${track}.sh"

    echo ""
    echo "═══════════════════════════════════════════════════════════════════════════════"
    echo "Running Track ${track^^}"
    echo "═══════════════════════════════════════════════════════════════════════════════"

    if [[ ! -f "${script}" ]]; then
        echo "ERROR: Script not found: ${script}"
        return 1
    fi

    # Log file
    local log_file="${LOG_DIR}/track_${track}_${TIMESTAMP}.log"

    echo "Log: ${log_file}"
    echo ""

    # Run the track
    if bash "${script}" 2>&1 | tee "${log_file}"; then
        echo ""
        echo "✓ Track ${track^^} completed successfully"
    else
        echo ""
        echo "✗ Track ${track^^} failed"
        return 1
    fi
}

# Track execution
FAILED_TRACKS=""
COMPLETED_TRACKS=""

for track in ${TRACKS_TO_RUN}; do
    if run_track "${track}"; then
        COMPLETED_TRACKS="${COMPLETED_TRACKS} ${track}"
    else
        FAILED_TRACKS="${FAILED_TRACKS} ${track}"
    fi

    # Brief pause between tracks
    sleep 5
done

# Summary
echo ""
echo "═══════════════════════════════════════════════════════════════════════════════"
echo "BENCHMARK COMPLETE"
echo "═══════════════════════════════════════════════════════════════════════════════"
echo ""
echo "Completed tracks: ${COMPLETED_TRACKS:-none}"
echo "Failed tracks:    ${FAILED_TRACKS:-none}"
echo ""

# Collect and analyze results
echo "Collecting metrics..."
if python3 "${SCRIPT_DIR}/collect_metrics.py" --results_dir "${RESULTS_DIR}" --output "${RESULTS_DIR}/benchmark_report_${TIMESTAMP}.json"; then
    echo ""
    echo "Report saved to: ${RESULTS_DIR}/benchmark_report_${TIMESTAMP}.json"
fi

# Generate plots if matplotlib is available
echo ""
echo "Generating visualizations..."
if python3 "${PROJECT_DIR}/results/templates/plot_results.py" --results_dir "${RESULTS_DIR}" --output_dir "${RESULTS_DIR}/plots_${TIMESTAMP}" 2>/dev/null; then
    echo "Plots saved to: ${RESULTS_DIR}/plots_${TIMESTAMP}"
else
    echo "WARNING: Could not generate plots (matplotlib may not be installed)"
fi

echo ""
echo "═══════════════════════════════════════════════════════════════════════════════"
echo "Results directory: ${RESULTS_DIR}"
echo "═══════════════════════════════════════════════════════════════════════════════"
ls -la "${RESULTS_DIR}"
