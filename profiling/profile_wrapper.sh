#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════════
# Nsight Systems Profiling Wrapper
# Author: Deepak Soni
# ═══════════════════════════════════════════════════════════════════════════════
#
# This script wraps training commands with Nsight Systems profiling.
# It captures CUDA kernels, NCCL operations, and creates timeline visualizations.
#
# Usage:
#   ./profile_wrapper.sh <track> [options]
#
# Examples:
#   ./profile_wrapper.sh track_a
#   ./profile_wrapper.sh track_d --duration 30
#
# ═══════════════════════════════════════════════════════════════════════════════

set -e

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"
PROFILING_DIR="${PROFILING_DIR:-/mnt/fss/profiling}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# Default settings
TRACK="${1:-track_a}"
DURATION="${2:-60}"
DELAY="${3:-5}"

# Parse arguments
shift || true
while [[ $# -gt 0 ]]; do
    case $1 in
        --duration)
            DURATION="$2"
            shift 2
            ;;
        --delay)
            DELAY="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Output directory
OUTPUT_DIR="${PROFILING_DIR}/${TRACK}_${TIMESTAMP}"
mkdir -p "${OUTPUT_DIR}"

echo "═══════════════════════════════════════════════════════════════════════════════"
echo "Nsight Systems Profiling"
echo "═══════════════════════════════════════════════════════════════════════════════"
echo "Track: ${TRACK}"
echo "Duration: ${DURATION}s"
echo "Delay: ${DELAY}s"
echo "Output: ${OUTPUT_DIR}"
echo "═══════════════════════════════════════════════════════════════════════════════"

# Check if nsys is available
NSYS_CMD=""
if command -v nsys &> /dev/null; then
    NSYS_CMD="nsys"
elif [[ -f "/opt/nvidia/nsight-systems/*/bin/nsys" ]]; then
    NSYS_CMD=$(ls /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | head -1)
else
    echo "WARNING: nsys not found in PATH"
    echo ""
    echo "Nsight Systems installer is available at FSS:"
    echo "  /mnt/coecommonfss/llmcore/LLM-training/vLLMvsTritonvsHFTGI/offline-packages/nsight-systems-cli-2025.6.1.deb"
    echo ""
    echo "To install on worker nodes:"
    echo "  sudo dpkg -i /mnt/coecommonfss/llmcore/LLM-training/vLLMvsTritonvsHFTGI/offline-packages/nsight-systems-cli-2025.6.1.deb"
    echo ""
    echo "After installation, nsys will be available at:"
    echo "  /opt/nvidia/nsight-systems/2025.6.1/bin/nsys"
    echo ""
    # Try the expected installation path
    if [[ -f "/opt/nvidia/nsight-systems/2025.6.1/bin/nsys" ]]; then
        NSYS_CMD="/opt/nvidia/nsight-systems/2025.6.1/bin/nsys"
        echo "Found nsys at: ${NSYS_CMD}"
    else
        echo "ERROR: nsys not found. Please install Nsight Systems first."
        exit 1
    fi
fi

echo "Using nsys: ${NSYS_CMD}"

# Determine the training script based on track
case ${TRACK} in
    track_a)
        TRAIN_SCRIPT="${PROJECT_DIR}/scripts/run_track_a.sh"
        ;;
    track_b)
        TRAIN_SCRIPT="${PROJECT_DIR}/scripts/run_track_b.sh"
        ;;
    track_c)
        TRAIN_SCRIPT="${PROJECT_DIR}/scripts/run_track_c.sh"
        ;;
    track_d)
        TRAIN_SCRIPT="${PROJECT_DIR}/scripts/run_track_d.sh"
        ;;
    track_e)
        TRAIN_SCRIPT="${PROJECT_DIR}/scripts/run_track_e.sh"
        ;;
    *)
        echo "Unknown track: ${TRACK}"
        echo "Available tracks: track_a, track_b, track_c, track_d, track_e"
        exit 1
        ;;
esac

# Nsight Systems profiling command
# Key options:
#   -t cuda,nvtx,osrt,cudnn,cublas  : Trace types
#   --cuda-memory-usage=true        : Track memory allocations
#   --gpuctxsw=true                 : GPU context switches
#   --capture-range=cudaProfilerApi : Use cudaProfilerStart/Stop in code
#   --capture-range-end=stop        : Stop when cudaProfilerStop called

echo "Starting Nsight Systems profiling..."
echo ""

${NSYS_CMD} profile \
    --trace=cuda,nvtx,osrt,cudnn,cublas \
    --cuda-memory-usage=true \
    --gpuctxsw=true \
    --sample=cpu \
    --cpuctxsw=process-tree \
    --output="${OUTPUT_DIR}/${TRACK}_profile" \
    --force-overwrite=true \
    --delay=${DELAY} \
    --duration=${DURATION} \
    --stats=true \
    bash "${TRAIN_SCRIPT}"

echo ""
echo "═══════════════════════════════════════════════════════════════════════════════"
echo "Profiling Complete"
echo "═══════════════════════════════════════════════════════════════════════════════"
echo ""
echo "Output files:"
echo "  Profile: ${OUTPUT_DIR}/${TRACK}_profile.nsys-rep"
echo "  Stats:   ${OUTPUT_DIR}/${TRACK}_profile.sqlite"
echo ""
echo "To view the profile:"
echo "  1. Download ${OUTPUT_DIR}/${TRACK}_profile.nsys-rep"
echo "  2. Open with Nsight Systems GUI"
echo ""
echo "To export stats:"
echo "  nsys stats ${OUTPUT_DIR}/${TRACK}_profile.nsys-rep"
echo ""
echo "To analyze NCCL operations:"
echo "  nsys stats --report cuda_gpu_trace ${OUTPUT_DIR}/${TRACK}_profile.nsys-rep"
echo ""

# Generate summary stats
echo "Generating summary statistics..."
${NSYS_CMD} stats \
    --report cuda_gpu_kern_sum \
    --format csv \
    --output "${OUTPUT_DIR}/${TRACK}_kernel_summary" \
    "${OUTPUT_DIR}/${TRACK}_profile.nsys-rep" 2>/dev/null || true

${NSYS_CMD} stats \
    --report cuda_api_sum \
    --format csv \
    --output "${OUTPUT_DIR}/${TRACK}_cuda_api_summary" \
    "${OUTPUT_DIR}/${TRACK}_profile.nsys-rep" 2>/dev/null || true

echo ""
echo "Summary files generated in: ${OUTPUT_DIR}"
ls -la "${OUTPUT_DIR}"
