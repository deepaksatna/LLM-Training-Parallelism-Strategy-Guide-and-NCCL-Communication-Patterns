#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════════
# NCCL Environment Configuration for OCI OKE
# Author: Deepak Soni
# ═══════════════════════════════════════════════════════════════════════════════
#
# This script configures NCCL for optimal performance on OCI.
# Source this file before running distributed training:
#   source /mnt/fss/configs/nccl_env.sh
#
# ═══════════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════════
# NCCL DEBUG SETTINGS
# ═══════════════════════════════════════════════════════════════════════════════

# Debug level: WARN, INFO, TRACE
# Use INFO for benchmarking, TRACE for deep debugging
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"

# Debug subsystems: ALL, INIT, NET, GRAPH, TUNING, ENV, ALLOC
export NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-ALL}"

# Log file (use %h for hostname, %p for PID)
export NCCL_DEBUG_FILE="${LOG_DIR:-/mnt/fss/logs}/nccl_%h_%p.log"

# ═══════════════════════════════════════════════════════════════════════════════
# NETWORK CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

# Disable InfiniBand (OCI uses TCP/IP for cross-node)
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

# Network interface for NCCL
# Auto-detect if not set
if [[ -z "${NCCL_SOCKET_IFNAME}" ]]; then
    # Try to detect the primary interface
    DETECTED_IF=$(ip route get 8.8.8.8 2>/dev/null | awk '{print $5; exit}')
    if [[ -n "${DETECTED_IF}" ]]; then
        export NCCL_SOCKET_IFNAME="${DETECTED_IF}"
    else
        # Fallback to eth0
        export NCCL_SOCKET_IFNAME="eth0"
    fi
fi

# Network buffers for better throughput
export NCCL_SOCKET_NTHREADS="${NCCL_SOCKET_NTHREADS:-4}"
export NCCL_NSOCKS_PERTHREAD="${NCCL_NSOCKS_PERTHREAD:-4}"
export NCCL_BUFFSIZE="${NCCL_BUFFSIZE:-16777216}"  # 16MB

# ═══════════════════════════════════════════════════════════════════════════════
# TIMEOUT AND ERROR HANDLING
# ═══════════════════════════════════════════════════════════════════════════════

# Timeout in seconds (30 minutes for large models)
export NCCL_TIMEOUT="${NCCL_TIMEOUT:-1800}"

# Enable async error handling
export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"

# Retry on connection errors
export NCCL_MIN_NCHANNELS="${NCCL_MIN_NCHANNELS:-4}"

# ═══════════════════════════════════════════════════════════════════════════════
# PERFORMANCE TUNING
# ═══════════════════════════════════════════════════════════════════════════════

# Tree algorithm for AllReduce (good for multi-node)
export NCCL_TREE_THRESHOLD="${NCCL_TREE_THRESHOLD:-0}"

# Number of channels
export NCCL_MIN_NCHANNELS="${NCCL_MIN_NCHANNELS:-4}"
export NCCL_MAX_NCHANNELS="${NCCL_MAX_NCHANNELS:-16}"

# Protocol selection (Simple, LL, LL128)
# Let NCCL auto-select based on message size
# export NCCL_PROTO="Simple"

# ═══════════════════════════════════════════════════════════════════════════════
# CUDA CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

# Memory allocator configuration
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:512}"

# Disable memory caching for debugging (uncomment if needed)
# export PYTORCH_NO_CUDA_MEMORY_CACHING=1

# ═══════════════════════════════════════════════════════════════════════════════
# PYTORCH DISTRIBUTED CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

# Master port for distributed training
export MASTER_PORT="${MASTER_PORT:-29500}"

# Timeout for distributed operations (matches NCCL)
export TORCH_DISTRIBUTED_DEBUG="${TORCH_DISTRIBUTED_DEBUG:-DETAIL}"
export TORCH_NCCL_BLOCKING_WAIT="${TORCH_NCCL_BLOCKING_WAIT:-1}"

# ═══════════════════════════════════════════════════════════════════════════════
# PRINT CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

echo "═══════════════════════════════════════════════════════════════════════════════"
echo "NCCL Configuration Loaded"
echo "═══════════════════════════════════════════════════════════════════════════════"
echo "NCCL_DEBUG:          ${NCCL_DEBUG}"
echo "NCCL_SOCKET_IFNAME:  ${NCCL_SOCKET_IFNAME}"
echo "NCCL_DEBUG_FILE:     ${NCCL_DEBUG_FILE}"
echo "NCCL_IB_DISABLE:     ${NCCL_IB_DISABLE}"
echo "NCCL_TIMEOUT:        ${NCCL_TIMEOUT}"
echo "NCCL_BUFFSIZE:       ${NCCL_BUFFSIZE}"
echo "═══════════════════════════════════════════════════════════════════════════════"
