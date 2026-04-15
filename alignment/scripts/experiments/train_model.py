#!/usr/bin/env python3
"""
Train or compute alignment models.

Unified script for all alignment methods (classical and neural).

Usage:
    # Classical methods (compute transforms, no training)
    python train_model.py icp           # Compute ICP transforms
    python train_model.py icppca        # Compute PCA-ICP transforms

    # Neural methods (train model)
    python train_model.py pointnet      # Train PointNet (50k steps)
    python train_model.py pointnet2     # Train PointNet++
    python train_model.py pointnetvae   # Train PointNet VAE
    python train_model.py pointnet_icppca  # Train with ICPPCA pre-alignment

    # Options
    python train_model.py pointnet --steps 100000     # Custom steps
    python train_model.py pointnet --continue         # Continue from existing session

Available models:
    Classical (no training):
        - icp: Point-to-point ICP alignment
        - icppca: PCA pre-alignment + ICP refinement

    Neural (trainable):
        - pointnet: PointNet encoder + pose regression
        - pointnet2: PointNet++ encoder + pose regression
        - pointnetvae: VAE with probabilistic pose estimation
        - pointnet_icppca: ICPPCA pre-alignment + PointNet residual correction
"""

import sys
import argparse
import subprocess
import json
from pathlib import Path
from datetime import datetime
from typing import Optional

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
SESSIONS_DIR = PROJECT_ROOT / "instance" / "sessions"
CONFIGS_DIR = PROJECT_ROOT / "alignment" / "models" / "networks" / "default_configs"

# All available models
ALL_MODELS = ["icp", "icppca", "pointnet", "pointnet2", "pointnetvae", "pointnet_icppca", "pointnetlk", "pointnetlk_official", "pointnet_icppca_correction", "pcaicp_pointnet_refine"]
CLASSICAL_MODELS = {"icp", "icppca"}
NEURAL_MODELS = {"pointnet", "pointnet2", "pointnetvae", "pointnet_icppca", "pointnetlk", "pointnetlk_official", "pointnet_icppca_correction", "pcaicp_pointnet_refine"}

DEFAULT_STEPS = 50000
DEFAULT_SAVE_EVERY = 2000
DEFAULT_LOG_EVERY = 200


def find_session(model_type: str) -> Optional[Path]:
    """Find existing session for model type."""
    if not SESSIONS_DIR.exists():
        return None

    # Use exact suffix matching to avoid model_icp matching model_icppca
    suffix = f"__model_{model_type}"
    sessions = sorted([
        d for d in SESSIONS_DIR.iterdir()
        if d.is_dir() and d.name.endswith(suffix)
    ], key=lambda x: x.name, reverse=True)

    return sessions[0] if sessions else None


def get_session_step(session_dir: Path) -> int:
    """Get current step from session."""
    checkpoints_dir = session_dir / "checkpoints"
    if not checkpoints_dir.exists():
        return 0

    step_files = sorted(checkpoints_dir.glob("step_*.pt"), reverse=True)
    if not step_files:
        return 0

    return int(step_files[0].stem.split("_")[1])


def run_classical(model_type: str, args):
    """Run classical alignment (compute transforms, no training)."""
    print(f"\n{'=' * 60}")
    print(f"COMPUTE {model_type.upper()} TRANSFORMS")
    print(f"{'=' * 60}")

    # Import here to avoid loading torch unnecessarily
    sys.path.insert(0, str(PROJECT_ROOT))
    from alignment.models.training.train import compute_transforms, CheckpointManager
    from alignment.models.training.dataset import DEFAULT_GLOBAL_SCALE

    # Dataset path
    from alignment.utils.data import get_training_dataset_path
    dataset_path = get_training_dataset_path()
    if not dataset_path.exists():
        print(f"Error: Dataset not found: {dataset_path}")
        sys.exit(1)

    # Check for existing session
    existing = find_session(model_type)
    if existing:
        transforms_path = existing / "data" / "transforms.pkl"
        if transforms_path.exists():
            print(f"\nExisting session found: {existing.name}")
            print(f"Transforms already computed: {transforms_path}")

            # Load summary
            summary_path = existing / "summary.json"
            if summary_path.exists():
                with open(summary_path) as f:
                    summary = json.load(f)
                print(f"  Samples: {summary.get('total_samples', 'N/A')}")
                print(f"  Mean CD: {summary.get('mean_cd', 'N/A'):.6f}" if summary.get('mean_cd') else "")

            if not args.force:
                print("\nUse --force to recompute.")
                return
            print("\nRecomputing (--force specified)...")

    # Create new session
    session_name = f"model_{model_type}"
    ckpt_manager = CheckpointManager(str(SESSIONS_DIR), session_suffix=session_name)

    print(f"\nSession: {ckpt_manager.session_id}")
    print(f"Dataset: {dataset_path}")

    # Save config
    config = {
        'model': {'type': model_type},
        'data': {
            'training_dataset_path': str(dataset_path),
            'global_scale': DEFAULT_GLOBAL_SCALE,
            'n_points': 2048,
        },
    }
    ckpt_manager.save_config(config)

    # Compute transforms
    transforms_path = compute_transforms(
        model_name=model_type,
        hdf5_path=str(dataset_path),
        session_dir=ckpt_manager.session_dir,
        global_scale=DEFAULT_GLOBAL_SCALE,
        n_points=2048,
        seed=42,
    )

    print(f"\n{'=' * 60}")
    print(f"COMPLETE: {model_type.upper()}")
    print(f"Session: {ckpt_manager.session_id}")
    print(f"Transforms: {transforms_path}")
    print(f"{'=' * 60}")


def run_neural(model_type: str, args):
    """Run neural network training."""
    config_path = CONFIGS_DIR / f"{model_type}.yaml"

    if not config_path.exists():
        print(f"Config not found: {config_path}")
        sys.exit(1)

    print(f"\n{'=' * 60}")
    print(f"TRAIN {model_type.upper()}")
    print(f"{'=' * 60}")
    print(f"Config: {config_path}")
    print(f"Steps: {args.steps}")

    # Build command
    cmd = [
        sys.executable, "-m", "alignment.models.training.train",
        "--config", str(config_path),
        "--step-mode",
        "--total-steps", str(args.steps),
        "--save-every-steps", str(args.save_every),
        "--log-every-steps", str(args.log_every),
    ]

    # Check for existing session
    existing = find_session(model_type)
    if args.continue_training and existing:
        current_step = get_session_step(existing)
        print(f"Continuing: {existing.name} (step {current_step})")
        cmd.extend(["--continue-training", "--session", existing.name])
    else:
        session_name = f"model_{model_type}"
        print(f"New session: {session_name}")
        cmd.extend(["--session-name", session_name])

    print(f"\nCommand: {' '.join(cmd)}\n")
    print("=" * 60)

    # Run training
    try:
        subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
        print(f"\n{'=' * 60}")
        print(f"Training complete: {model_type}")
        print(f"{'=' * 60}")
    except subprocess.CalledProcessError as e:
        print(f"\nTraining failed with code {e.returncode}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\nTraining interrupted.")
        sys.exit(0)


def list_sessions():
    """List all training sessions."""
    if not SESSIONS_DIR.exists():
        print("No sessions found.")
        return

    print(f"\n{'=' * 60}")
    print("TRAINING SESSIONS")
    print(f"{'=' * 60}")

    for model_type in ALL_MODELS:
        sessions = sorted([
            d for d in SESSIONS_DIR.iterdir()
            if d.is_dir() and f"model_{model_type}" in d.name
        ], key=lambda x: x.name, reverse=True)

        if sessions:
            latest = sessions[0]
            print(f"\n{model_type}:")

            # Check for transforms (classical) or checkpoints (neural)
            if model_type in CLASSICAL_MODELS:
                transforms_path = latest / "data" / "transforms.pkl"
                if transforms_path.exists():
                    summary_path = latest / "summary.json"
                    if summary_path.exists():
                        with open(summary_path) as f:
                            summary = json.load(f)
                        print(f"  {latest.name}")
                        print(f"    Samples: {summary.get('total_samples', 'N/A')}")
                        mean_cd = summary.get('mean_cd')
                        if mean_cd:
                            print(f"    Mean CD: {mean_cd:.6f}")
                else:
                    print(f"  {latest.name} (no transforms)")
            else:
                checkpoints_dir = latest / "checkpoints"
                if checkpoints_dir.exists():
                    step_files = sorted(checkpoints_dir.glob("step_*.pt"), reverse=True)
                    if step_files:
                        latest_step = int(step_files[0].stem.split("_")[1])
                        print(f"  {latest.name}")
                        print(f"    Latest step: {latest_step}")

                        summary_path = latest / "summary.json"
                        if summary_path.exists():
                            with open(summary_path) as f:
                                summary = json.load(f)
                            train_cd = summary.get('final_train_cd')
                            if train_cd:
                                print(f"    Final train CD: {train_cd:.6f}")

    print(f"\n{'=' * 60}")


def main():
    parser = argparse.ArgumentParser(
        description="Train or compute alignment models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("model", type=str, nargs='?', choices=ALL_MODELS,
                        help="Model to train/compute")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS,
                        help=f"Total training steps (default: {DEFAULT_STEPS})")
    parser.add_argument("--continue", dest="continue_training", action="store_true",
                        help="Continue from existing session")
    parser.add_argument("--save-every", type=int, default=DEFAULT_SAVE_EVERY,
                        help=f"Save every N steps (default: {DEFAULT_SAVE_EVERY})")
    parser.add_argument("--log-every", type=int, default=DEFAULT_LOG_EVERY,
                        help=f"Log every N steps (default: {DEFAULT_LOG_EVERY})")
    parser.add_argument("--force", action="store_true",
                        help="Force recompute (for classical methods)")
    parser.add_argument("--list", action="store_true",
                        help="List all sessions and exit")
    args = parser.parse_args()

    # Handle list command
    if args.list:
        list_sessions()
        return

    # Require model if not listing
    if not args.model:
        parser.print_help()
        print(f"\nAvailable models: {', '.join(ALL_MODELS)}")
        sys.exit(1)

    # Dispatch based on model type
    if args.model in CLASSICAL_MODELS:
        run_classical(args.model, args)
    else:
        run_neural(args.model, args)


if __name__ == "__main__":
    main()
