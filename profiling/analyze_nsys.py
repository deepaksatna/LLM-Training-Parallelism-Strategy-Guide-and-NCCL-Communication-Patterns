#!/usr/bin/env python3
"""
Nsight Systems Profile Analyzer

Analyzes .nsys-rep profiles to extract NCCL communication patterns
and generate reports for the benchmark.

Usage:
    python analyze_nsys.py <profile.nsys-rep> [--output <dir>]
    python analyze_nsys.py --compare <profile1.nsys-rep> <profile2.nsys-rep>

Author: Deepak Soni
"""

import argparse
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from collections import defaultdict


@dataclass
class NCCLOperation:
    """Represents an NCCL collective operation."""
    name: str
    duration_ns: int
    start_ns: int
    end_ns: int
    size_bytes: Optional[int] = None


@dataclass
class KernelSummary:
    """Summary of a kernel type."""
    name: str
    count: int
    total_time_ns: int
    avg_time_ns: float
    min_time_ns: int
    max_time_ns: int


@dataclass
class ProfileAnalysis:
    """Complete analysis of a profile."""
    profile_path: str
    total_time_s: float
    gpu_active_time_s: float
    nccl_operations: List[Dict[str, Any]]
    kernel_summary: List[Dict[str, Any]]
    communication_breakdown: Dict[str, float]
    memory_stats: Dict[str, Any]


def export_sqlite(nsys_rep_path: Path) -> Path:
    """Export .nsys-rep to SQLite for analysis."""
    sqlite_path = nsys_rep_path.with_suffix('.sqlite')

    if not sqlite_path.exists():
        print(f"Exporting {nsys_rep_path} to SQLite...")
        subprocess.run([
            'nsys', 'export',
            '--type=sqlite',
            '--output', str(sqlite_path),
            str(nsys_rep_path)
        ], check=True)

    return sqlite_path


def analyze_nccl_operations(conn: sqlite3.Connection) -> List[NCCLOperation]:
    """Extract NCCL operations from the profile."""
    nccl_ops = []

    # Query for NCCL kernels (they contain 'nccl' in the name)
    cursor = conn.execute("""
        SELECT
            shortName as name,
            end - start as duration,
            start,
            end
        FROM CUPTI_ACTIVITY_KIND_KERNEL
        WHERE shortName LIKE '%nccl%'
           OR shortName LIKE '%Nccl%'
           OR shortName LIKE '%NCCL%'
        ORDER BY start
    """)

    for row in cursor:
        nccl_ops.append(NCCLOperation(
            name=row[0],
            duration_ns=row[1],
            start_ns=row[2],
            end_ns=row[3],
        ))

    return nccl_ops


def categorize_nccl_ops(ops: List[NCCLOperation]) -> Dict[str, List[NCCLOperation]]:
    """Categorize NCCL operations by type."""
    categories = defaultdict(list)

    for op in ops:
        name_lower = op.name.lower()
        if 'allreduce' in name_lower:
            categories['AllReduce'].append(op)
        elif 'allgather' in name_lower:
            categories['AllGather'].append(op)
        elif 'reducescatter' in name_lower:
            categories['ReduceScatter'].append(op)
        elif 'broadcast' in name_lower:
            categories['Broadcast'].append(op)
        elif 'send' in name_lower:
            categories['Send'].append(op)
        elif 'recv' in name_lower:
            categories['Recv'].append(op)
        else:
            categories['Other'].append(op)

    return dict(categories)


def analyze_kernels(conn: sqlite3.Connection) -> List[KernelSummary]:
    """Analyze kernel execution statistics."""
    cursor = conn.execute("""
        SELECT
            shortName,
            COUNT(*) as count,
            SUM(end - start) as total_time,
            AVG(end - start) as avg_time,
            MIN(end - start) as min_time,
            MAX(end - start) as max_time
        FROM CUPTI_ACTIVITY_KIND_KERNEL
        GROUP BY shortName
        ORDER BY total_time DESC
        LIMIT 50
    """)

    summaries = []
    for row in cursor:
        summaries.append(KernelSummary(
            name=row[0],
            count=row[1],
            total_time_ns=row[2],
            avg_time_ns=row[3],
            min_time_ns=row[4],
            max_time_ns=row[5],
        ))

    return summaries


def get_memory_stats(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Extract memory allocation statistics."""
    stats = {}

    try:
        cursor = conn.execute("""
            SELECT
                SUM(bytes) as total_allocated,
                MAX(bytes) as max_allocation,
                COUNT(*) as num_allocations
            FROM CUPTI_ACTIVITY_KIND_MEMORY2
            WHERE memoryOperationType = 1
        """)
        row = cursor.fetchone()
        if row and row[0]:
            stats['total_allocated_bytes'] = row[0]
            stats['max_allocation_bytes'] = row[1]
            stats['num_allocations'] = row[2]
    except sqlite3.OperationalError:
        # Table might not exist
        pass

    return stats


def analyze_profile(nsys_rep_path: Path) -> ProfileAnalysis:
    """Perform complete analysis of a profile."""
    sqlite_path = export_sqlite(nsys_rep_path)
    conn = sqlite3.connect(str(sqlite_path))

    # Get total profile time
    cursor = conn.execute("""
        SELECT MIN(start), MAX(end) FROM CUPTI_ACTIVITY_KIND_KERNEL
    """)
    row = cursor.fetchone()
    total_time_ns = (row[1] - row[0]) if row[0] and row[1] else 0

    # Analyze NCCL operations
    nccl_ops = analyze_nccl_operations(conn)
    nccl_categories = categorize_nccl_ops(nccl_ops)

    # Calculate communication breakdown
    total_nccl_time = sum(op.duration_ns for op in nccl_ops)
    comm_breakdown = {}
    for category, ops in nccl_categories.items():
        category_time = sum(op.duration_ns for op in ops)
        comm_breakdown[category] = {
            'count': len(ops),
            'total_time_ms': category_time / 1e6,
            'percentage': (category_time / total_nccl_time * 100) if total_nccl_time > 0 else 0,
        }

    # Analyze kernels
    kernel_summary = analyze_kernels(conn)

    # GPU active time
    cursor = conn.execute("""
        SELECT SUM(end - start) FROM CUPTI_ACTIVITY_KIND_KERNEL
    """)
    gpu_active_ns = cursor.fetchone()[0] or 0

    # Memory stats
    memory_stats = get_memory_stats(conn)

    conn.close()

    return ProfileAnalysis(
        profile_path=str(nsys_rep_path),
        total_time_s=total_time_ns / 1e9,
        gpu_active_time_s=gpu_active_ns / 1e9,
        nccl_operations=[asdict(op) for op in nccl_ops[:100]],  # Limit to first 100
        kernel_summary=[asdict(k) for k in kernel_summary],
        communication_breakdown=comm_breakdown,
        memory_stats=memory_stats,
    )


def print_analysis(analysis: ProfileAnalysis):
    """Print analysis results to console."""
    print("=" * 70)
    print("NSIGHT SYSTEMS PROFILE ANALYSIS")
    print("=" * 70)
    print(f"Profile: {analysis.profile_path}")
    print(f"Total time: {analysis.total_time_s:.2f}s")
    print(f"GPU active time: {analysis.gpu_active_time_s:.2f}s")
    print()

    print("-" * 70)
    print("NCCL COMMUNICATION BREAKDOWN")
    print("-" * 70)
    for category, stats in sorted(analysis.communication_breakdown.items(),
                                   key=lambda x: x[1]['total_time_ms'], reverse=True):
        print(f"  {category:15s}: {stats['count']:5d} calls, "
              f"{stats['total_time_ms']:10.2f}ms ({stats['percentage']:5.1f}%)")

    # Identify parallelism type based on NCCL operations
    print()
    print("-" * 70)
    print("PARALLELISM DETECTION")
    print("-" * 70)

    has_allreduce = 'AllReduce' in analysis.communication_breakdown
    has_send_recv = 'Send' in analysis.communication_breakdown or 'Recv' in analysis.communication_breakdown
    has_allgather = 'AllGather' in analysis.communication_breakdown

    if has_send_recv and has_allreduce:
        print("  Detected: HYBRID (Pipeline + Data/Tensor Parallelism)")
        print("    - ncclSend/ncclRecv: Pipeline parallelism (activations)")
        print("    - ncclAllReduce: Data or Tensor parallelism (gradients/partial results)")
    elif has_send_recv:
        print("  Detected: PIPELINE PARALLELISM")
        print("    - ncclSend/ncclRecv: Activation transfers between stages")
    elif has_allreduce and has_allgather:
        print("  Detected: TENSOR PARALLELISM")
        print("    - ncclAllReduce: Partial results aggregation")
        print("    - ncclAllGather: Weight gathering")
    elif has_allreduce:
        print("  Detected: DATA PARALLELISM (DDP)")
        print("    - ncclAllReduce: Gradient synchronization")
    else:
        print("  Detected: UNKNOWN or SINGLE GPU")

    print()
    print("-" * 70)
    print("TOP 10 KERNELS BY TIME")
    print("-" * 70)
    for i, k in enumerate(analysis.kernel_summary[:10], 1):
        time_ms = k['total_time_ns'] / 1e6
        print(f"  {i:2d}. {k['name'][:50]:50s} {time_ms:10.2f}ms ({k['count']} calls)")

    if analysis.memory_stats:
        print()
        print("-" * 70)
        print("MEMORY STATISTICS")
        print("-" * 70)
        if 'total_allocated_bytes' in analysis.memory_stats:
            total_gb = analysis.memory_stats['total_allocated_bytes'] / 1e9
            max_gb = analysis.memory_stats['max_allocation_bytes'] / 1e9
            print(f"  Total allocated: {total_gb:.2f} GB")
            print(f"  Max allocation: {max_gb:.2f} GB")
            print(f"  Num allocations: {analysis.memory_stats['num_allocations']}")

    print("=" * 70)


def compare_profiles(profiles: List[Path], output_dir: Optional[Path] = None):
    """Compare multiple profiles."""
    analyses = [analyze_profile(p) for p in profiles]

    print("=" * 70)
    print("PROFILE COMPARISON")
    print("=" * 70)
    print()

    # Header
    print(f"{'Metric':<30}", end='')
    for a in analyses:
        name = Path(a.profile_path).stem[:20]
        print(f"{name:>25}", end='')
    print()
    print("-" * (30 + 25 * len(analyses)))

    # Total time
    print(f"{'Total Time (s)':<30}", end='')
    for a in analyses:
        print(f"{a.total_time_s:>25.2f}", end='')
    print()

    # GPU active time
    print(f"{'GPU Active Time (s)':<30}", end='')
    for a in analyses:
        print(f"{a.gpu_active_time_s:>25.2f}", end='')
    print()

    # NCCL categories
    all_categories = set()
    for a in analyses:
        all_categories.update(a.communication_breakdown.keys())

    print()
    print("NCCL Operations (count):")
    for cat in sorted(all_categories):
        print(f"  {cat:<28}", end='')
        for a in analyses:
            count = a.communication_breakdown.get(cat, {}).get('count', 0)
            print(f"{count:>25}", end='')
        print()

    print()
    print("NCCL Time (ms):")
    for cat in sorted(all_categories):
        print(f"  {cat:<28}", end='')
        for a in analyses:
            time_ms = a.communication_breakdown.get(cat, {}).get('total_time_ms', 0)
            print(f"{time_ms:>25.2f}", end='')
        print()

    print("=" * 70)

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        comparison_file = output_dir / 'comparison.json'
        with open(comparison_file, 'w') as f:
            json.dump([asdict(a) for a in analyses], f, indent=2, default=str)
        print(f"\nComparison saved to: {comparison_file}")


def main():
    parser = argparse.ArgumentParser(description="Analyze Nsight Systems profiles")
    parser.add_argument('profiles', nargs='+', type=Path,
                       help='Path(s) to .nsys-rep profile(s)')
    parser.add_argument('--output', '-o', type=Path,
                       help='Output directory for analysis results')
    parser.add_argument('--compare', action='store_true',
                       help='Compare multiple profiles')
    parser.add_argument('--json', action='store_true',
                       help='Output as JSON')

    args = parser.parse_args()

    # Validate inputs
    for p in args.profiles:
        if not p.exists():
            print(f"ERROR: Profile not found: {p}", file=sys.stderr)
            sys.exit(1)

    if args.compare or len(args.profiles) > 1:
        compare_profiles(args.profiles, args.output)
    else:
        analysis = analyze_profile(args.profiles[0])

        if args.json:
            print(json.dumps(asdict(analysis), indent=2, default=str))
        else:
            print_analysis(analysis)

        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            output_file = args.output / f"{args.profiles[0].stem}_analysis.json"
            with open(output_file, 'w') as f:
                json.dump(asdict(analysis), f, indent=2, default=str)
            print(f"\nAnalysis saved to: {output_file}")


if __name__ == '__main__':
    main()
