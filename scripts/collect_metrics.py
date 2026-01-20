#!/usr/bin/env python3
"""
Metrics Collection and Aggregation Utility

Collects metrics from all benchmark tracks and generates comparison reports.

Usage:
    python collect_metrics.py --results_dir /mnt/fss/results
    python collect_metrics.py --results_dir /mnt/fss/results --output report.json

Author: Deepak Soni
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class TrackMetrics:
    """Aggregated metrics for a single track."""
    track_name: str
    experiment_name: str
    parallelism_type: str
    world_size: int

    # Performance metrics
    avg_tokens_per_sec: float
    peak_tokens_per_sec: float
    avg_step_time_ms: float

    # Communication metrics
    avg_comm_time_ms: float
    comm_fraction: float

    # Memory metrics
    peak_memory_gb: float

    # Loss metrics
    final_loss: float
    steps_completed: int

    # Pipeline metrics (if applicable)
    bubble_fraction: Optional[float] = None


def load_metrics_file(path: Path) -> Optional[Dict[str, Any]]:
    """Load a metrics JSON file."""
    try:
        with open(path, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Warning: Could not load {path}: {e}")
        return None


def analyze_track_metrics(metrics_data: Dict[str, Any], track_name: str) -> TrackMetrics:
    """Analyze metrics from a single track."""
    metrics_list = metrics_data.get('metrics', [])

    if not metrics_list:
        raise ValueError(f"No metrics found for track {track_name}")

    # Skip warmup steps (first 5)
    warmup_steps = 5
    stable_metrics = metrics_list[warmup_steps:] if len(metrics_list) > warmup_steps else metrics_list

    # Calculate averages
    tokens_per_sec = [m['tokens_per_sec'] for m in stable_metrics if 'tokens_per_sec' in m]
    step_times = [m['step_time_ms'] for m in stable_metrics if 'step_time_ms' in m]
    comm_times = [m.get('comm_time_ms', 0) for m in stable_metrics]
    memories = [m.get('memory_allocated_gb', 0) for m in stable_metrics]
    losses = [m.get('loss', 0) for m in stable_metrics if m.get('loss')]
    bubble_fractions = [m.get('bubble_fraction', 0) for m in stable_metrics if 'bubble_fraction' in m]

    avg_tokens = sum(tokens_per_sec) / len(tokens_per_sec) if tokens_per_sec else 0
    peak_tokens = max(tokens_per_sec) if tokens_per_sec else 0
    avg_step = sum(step_times) / len(step_times) if step_times else 0
    avg_comm = sum(comm_times) / len(comm_times) if comm_times else 0
    peak_memory = max(memories) if memories else 0
    final_loss = losses[-1] if losses else 0

    # Calculate communication fraction
    comm_fraction = avg_comm / avg_step if avg_step > 0 else 0

    # Bubble fraction for pipeline parallelism
    bubble_frac = sum(bubble_fractions) / len(bubble_fractions) if bubble_fractions else None

    # Determine parallelism type from experiment name
    experiment = metrics_data.get('experiment', track_name)
    if 'hybrid' in experiment.lower() or ('pp' in experiment.lower() and 'tp' in experiment.lower()):
        parallelism_type = 'Hybrid (PP+TP)'
    elif 'pipeline' in experiment.lower() or 'pp' in experiment.lower():
        parallelism_type = 'Pipeline (PP)'
    elif 'ddp' in experiment.lower() or 'data' in experiment.lower():
        parallelism_type = 'Data Parallel (DDP)'
    else:
        parallelism_type = 'Unknown'

    # Get world size from parallelism config if available
    parallelism_config = metrics_data.get('parallelism', {})
    world_size = parallelism_config.get('world_size', 1)

    return TrackMetrics(
        track_name=track_name,
        experiment_name=experiment,
        parallelism_type=parallelism_type,
        world_size=world_size,
        avg_tokens_per_sec=avg_tokens,
        peak_tokens_per_sec=peak_tokens,
        avg_step_time_ms=avg_step,
        avg_comm_time_ms=avg_comm,
        comm_fraction=comm_fraction,
        peak_memory_gb=peak_memory,
        final_loss=final_loss,
        steps_completed=len(metrics_list),
        bubble_fraction=bubble_frac,
    )


def find_metrics_files(results_dir: Path) -> Dict[str, Path]:
    """Find all metrics JSON files in the results directory."""
    metrics_files = {}

    for subdir in results_dir.iterdir():
        if subdir.is_dir():
            for json_file in subdir.glob('*_metrics.json'):
                track_name = subdir.name
                metrics_files[track_name] = json_file

    return metrics_files


def generate_comparison_report(tracks: List[TrackMetrics]) -> Dict[str, Any]:
    """Generate a comparison report across all tracks."""
    report = {
        'generated_at': datetime.now().isoformat(),
        'num_tracks': len(tracks),
        'tracks': [asdict(t) for t in tracks],
        'comparison': {},
    }

    if len(tracks) < 2:
        return report

    # Find baseline (Track A - single node DDP)
    baseline = next((t for t in tracks if 'track_a' in t.track_name.lower()), tracks[0])

    # Calculate speedups
    speedups = []
    for track in tracks:
        speedup = track.avg_tokens_per_sec / baseline.avg_tokens_per_sec if baseline.avg_tokens_per_sec > 0 else 1.0
        speedups.append({
            'track': track.track_name,
            'speedup_vs_baseline': speedup,
            'efficiency': speedup / (track.world_size / baseline.world_size) if baseline.world_size > 0 else 1.0,
        })

    report['comparison']['speedups'] = speedups

    # Communication overhead comparison
    comm_overhead = []
    for track in tracks:
        comm_overhead.append({
            'track': track.track_name,
            'comm_fraction_pct': track.comm_fraction * 100,
            'avg_comm_time_ms': track.avg_comm_time_ms,
        })

    report['comparison']['communication_overhead'] = comm_overhead

    # Memory comparison
    memory_comp = []
    for track in tracks:
        memory_comp.append({
            'track': track.track_name,
            'peak_memory_gb': track.peak_memory_gb,
        })

    report['comparison']['memory'] = memory_comp

    return report


def print_report(tracks: List[TrackMetrics]):
    """Print a formatted comparison report."""
    print("=" * 90)
    print("LLM TRAINING PARALLELISM BENCHMARK RESULTS")
    print("=" * 90)
    print()

    # Table header
    print(f"{'Track':<25} {'Type':<20} {'GPUs':<6} {'Tokens/s':<12} {'Step(ms)':<10} {'Comm%':<8} {'Mem(GB)':<8}")
    print("-" * 90)

    for t in sorted(tracks, key=lambda x: x.track_name):
        comm_pct = f"{t.comm_fraction*100:.1f}%" if t.comm_fraction else "N/A"
        print(f"{t.track_name:<25} {t.parallelism_type:<20} {t.world_size:<6} "
              f"{t.avg_tokens_per_sec:>10,.0f} {t.avg_step_time_ms:>10.1f} "
              f"{comm_pct:>8} {t.peak_memory_gb:>8.2f}")

    print("-" * 90)
    print()

    # Speedup analysis
    if len(tracks) >= 2:
        baseline = next((t for t in tracks if 'track_a' in t.track_name.lower()), tracks[0])
        print(f"Baseline: {baseline.track_name} ({baseline.avg_tokens_per_sec:,.0f} tokens/sec)")
        print()
        print("Speedup Analysis:")
        print(f"{'Track':<25} {'Speedup':<12} {'Scaling Efficiency':<20}")
        print("-" * 60)

        for t in sorted(tracks, key=lambda x: x.track_name):
            speedup = t.avg_tokens_per_sec / baseline.avg_tokens_per_sec if baseline.avg_tokens_per_sec > 0 else 1.0
            scale_factor = t.world_size / baseline.world_size if baseline.world_size > 0 else 1.0
            efficiency = speedup / scale_factor if scale_factor > 0 else 1.0
            print(f"{t.track_name:<25} {speedup:>10.2f}x {efficiency*100:>18.1f}%")

        print("-" * 60)

    # Pipeline bubble analysis
    pipeline_tracks = [t for t in tracks if t.bubble_fraction is not None]
    if pipeline_tracks:
        print()
        print("Pipeline Bubble Analysis:")
        print(f"{'Track':<25} {'Bubble Fraction':<20}")
        print("-" * 45)
        for t in sorted(pipeline_tracks, key=lambda x: x.track_name):
            print(f"{t.track_name:<25} {t.bubble_fraction*100:>18.1f}%")
        print("-" * 45)

    print()
    print("=" * 90)


def main():
    parser = argparse.ArgumentParser(description="Collect and analyze benchmark metrics")
    parser.add_argument('--results_dir', type=Path, default=Path('/mnt/fss/results'),
                       help='Directory containing benchmark results')
    parser.add_argument('--output', '-o', type=Path,
                       help='Output file for JSON report')
    parser.add_argument('--json', action='store_true',
                       help='Print output as JSON')

    args = parser.parse_args()

    if not args.results_dir.exists():
        print(f"ERROR: Results directory not found: {args.results_dir}")
        return 1

    # Find all metrics files
    metrics_files = find_metrics_files(args.results_dir)

    if not metrics_files:
        print(f"No metrics files found in {args.results_dir}")
        return 1

    print(f"Found {len(metrics_files)} benchmark results:")
    for track, path in sorted(metrics_files.items()):
        print(f"  - {track}: {path}")
    print()

    # Analyze each track
    tracks = []
    for track_name, metrics_path in metrics_files.items():
        metrics_data = load_metrics_file(metrics_path)
        if metrics_data:
            try:
                track_metrics = analyze_track_metrics(metrics_data, track_name)
                tracks.append(track_metrics)
            except Exception as e:
                print(f"Warning: Could not analyze {track_name}: {e}")

    if not tracks:
        print("No valid metrics found")
        return 1

    # Generate report
    report = generate_comparison_report(tracks)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_report(tracks)

    if args.output:
        with open(args.output, 'w') as f:
            json.dump(report, indent=2, fp=f)
        print(f"\nReport saved to: {args.output}")

    return 0


if __name__ == '__main__':
    exit(main())
