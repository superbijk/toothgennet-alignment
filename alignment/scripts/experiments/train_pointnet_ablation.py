#!/usr/bin/env python3
"""
Run data scaling experiment for ToothGenNet Alignment.

Trains models at different data percentages and evaluates them.

Usage:
    # Run full experiment with default percentages
    python scripts/run_experiment.py

    # Custom percentages
    python scripts/run_experiment.py --data-percents 0.1,0.2,0.4,0.8

    # Continue from specific percentage
    python scripts/run_experiment.py --start-from 0.4

    # Only assess (skip training)
    python scripts/run_experiment.py --assess-only
"""

import argparse
import subprocess
import sys
import json
import time
from pathlib import Path
from datetime import datetime


DEFAULT_DATA_PERCENTS = [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]
DEFAULT_TOTAL_STEPS = 50000
DEFAULT_SAVE_EVERY = 2000
DEFAULT_LOG_EVERY = 500


def run_training(
    data_percent: float,
    total_steps: int,
    save_every: int,
    log_every: int,
    config_path: str = 'models/configs/default.yaml',
) -> str:
    """Run training for a specific data percentage."""
    session_name = f"data_{int(data_percent * 100):03d}_pct"

    cmd = [
        sys.executable, '-m', 'models.training.train',
        '--config', config_path,
        '--step-mode',
        '--data-percent', str(data_percent),
        '--total-steps', str(total_steps),
        '--save-every-steps', str(save_every),
        '--log-every-steps', str(log_every),
        '--session-name', session_name,
    ]

    print(f"\n{'=' * 70}")
    print(f"TRAINING: {data_percent * 100:.0f}% data | {total_steps} steps")
    print(f"{'=' * 70}")
    print(f"Command: {' '.join(cmd)}")
    print()

    result = subprocess.run(cmd, check=False)

    if result.returncode != 0:
        print(f"\n⚠️ Training failed with return code {result.returncode}")
        return None

    # Find the created session (most recent with matching suffix)
    sessions_dir = Path('instance/sessions')
    matching = sorted([
        d for d in sessions_dir.iterdir()
        if d.is_dir() and session_name in d.name
    ], reverse=True)

    if matching:
        return matching[0].name
    return None


def run_assessment(session_id: str, mode: str = 'remaining') -> bool:
    """Run assessment for a session."""
    cmd = [
        sys.executable, 'scripts/experiments/evaluate.py',
        '--session', session_id,
        '--all-checkpoints',
        '--mode', mode,
    ]

    print(f"\n{'=' * 70}")
    print(f"ASSESSING: {session_id}")
    print(f"{'=' * 70}")
    print(f"Command: {' '.join(cmd)}")
    print()

    result = subprocess.run(cmd, check=False)

    return result.returncode == 0


def find_existing_sessions(data_percents: list) -> dict:
    """Find existing sessions for given data percentages."""
    sessions_dir = Path('instance/sessions')
    if not sessions_dir.exists():
        return {}

    existing = {}
    for pct in data_percents:
        suffix = f"data_{int(pct * 100):03d}_pct"
        matching = sorted([
            d for d in sessions_dir.iterdir()
            if d.is_dir() and suffix in d.name
        ], reverse=True)
        if matching:
            existing[pct] = matching[0].name

    return existing


def main():
    parser = argparse.ArgumentParser(description='Run data scaling experiment')
    parser.add_argument('--data-percents', type=str, default=None,
                        help='Comma-separated data percentages (e.g., 0.1,0.2,0.4,0.8)')
    parser.add_argument('--total-steps', type=int, default=DEFAULT_TOTAL_STEPS,
                        help=f'Total training steps per model (default: {DEFAULT_TOTAL_STEPS})')
    parser.add_argument('--save-every', type=int, default=DEFAULT_SAVE_EVERY,
                        help=f'Save checkpoint every N steps (default: {DEFAULT_SAVE_EVERY})')
    parser.add_argument('--log-every', type=int, default=DEFAULT_LOG_EVERY,
                        help=f'Log progress every N steps (default: {DEFAULT_LOG_EVERY})')
    parser.add_argument('--config', type=str, default='models/configs/default.yaml',
                        help='Path to config file')
    parser.add_argument('--start-from', type=float, default=None,
                        help='Start from specific percentage (skip earlier ones)')
    parser.add_argument('--assess-only', action='store_true',
                        help='Only run assessment, skip training')
    parser.add_argument('--skip-assess', action='store_true',
                        help='Skip assessment after training')
    parser.add_argument('--assess-mode', type=str, choices=['remaining', 'fixed_20pct', 'both'],
                        default='remaining',
                        help='Assessment mode (default: remaining)')

    args = parser.parse_args()

    # Parse data percentages
    if args.data_percents:
        data_percents = [float(x.strip()) for x in args.data_percents.split(',')]
    else:
        data_percents = DEFAULT_DATA_PERCENTS

    # Filter by start_from
    if args.start_from:
        data_percents = [p for p in data_percents if p >= args.start_from]

    print("=" * 70)
    print("ToothGenNet Alignment - Data Scaling Experiment")
    print("=" * 70)
    print(f"Data percentages: {[f'{p*100:.0f}%' for p in data_percents]}")
    print(f"Total steps: {args.total_steps}")
    print(f"Save every: {args.save_every} steps")
    print(f"Config: {args.config}")
    print()

    # Track sessions
    sessions = {}
    experiment_start = time.time()

    # Find existing sessions
    existing = find_existing_sessions(data_percents)
    if existing:
        print(f"Found {len(existing)} existing sessions:")
        for pct, sid in existing.items():
            print(f"  {pct*100:.0f}%: {sid}")
        print()

    # Training phase
    if not args.assess_only:
        print("\n" + "=" * 70)
        print("PHASE 1: TRAINING")
        print("=" * 70)

        for pct in data_percents:
            if pct in existing:
                print(f"\n⏭️ Skipping {pct*100:.0f}% (session exists: {existing[pct]})")
                sessions[pct] = existing[pct]
                continue

            session_id = run_training(
                data_percent=pct,
                total_steps=args.total_steps,
                save_every=args.save_every,
                log_every=args.log_every,
                config_path=args.config,
            )

            if session_id:
                sessions[pct] = session_id
                print(f"\n✅ Completed: {pct*100:.0f}% -> {session_id}")
            else:
                print(f"\n❌ Failed: {pct*100:.0f}%")
    else:
        sessions = existing

    # Assessment phase
    if not args.skip_assess and sessions:
        print("\n" + "=" * 70)
        print("PHASE 2: ASSESSMENT")
        print("=" * 70)

        for pct, session_id in sorted(sessions.items()):
            success = run_assessment(session_id, mode=args.assess_mode)
            if success:
                print(f"\n✅ Assessed: {pct*100:.0f}% ({session_id})")
            else:
                print(f"\n❌ Assessment failed: {pct*100:.0f}%")

    # Summary
    total_time = time.time() - experiment_start
    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)
    print(f"Total time: {total_time/60:.1f} minutes")
    print(f"\nSessions created:")
    for pct, session_id in sorted(sessions.items()):
        print(f"  {pct*100:.0f}%: {session_id}")

    # Save experiment summary
    summary = {
        'timestamp': datetime.now().isoformat(),
        'data_percents': data_percents,
        'total_steps': args.total_steps,
        'sessions': sessions,
        'total_time_sec': total_time,
    }

    summary_path = Path('instance/sessions') / 'experiment_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved: {summary_path}")


if __name__ == '__main__':
    main()
