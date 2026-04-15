#!/usr/bin/env python3
"""
Create a synthetic session folder for gPCA (pcaicp_pointnet).

gPCA uses a frozen PointNet for coarse alignment followed by PCA snap + ICP.
It has no training session of its own. This script creates a lightweight
session folder so it fits the session-centric data architecture.

Usage:
    python -m alignment.scripts.analysis_model.create_gpca_session
"""

import json
import shutil
import sys
import yaml
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from alignment.utils.data import get_training_dataset_path

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

SESSIONS_DIR = PROJECT_ROOT / 'instance' / 'sessions'
POINTNET_SESSION = '20260324_194924__model_pointnet'
GPCA_SESSION = '20260328_000000__model_pcaicp_pointnet'


def create_gpca_session(
    sessions_dir: Path = SESSIONS_DIR,
    pointnet_session_id: str = POINTNET_SESSION,
    gpca_session_id: str = GPCA_SESSION,
) -> Path:
    """Create synthetic session folder for gPCA method."""

    session_dir = sessions_dir / gpca_session_id

    if session_dir.exists():
        print(f"Session already exists: {session_dir}")
        return session_dir

    # Create directory structure
    session_dir.mkdir(parents=True)
    (session_dir / 'data').mkdir()

    # Config: reference the pointnet checkpoint
    pointnet_ckpt = (
        f'instance/sessions/{pointnet_session_id}/checkpoints/step_050000.pt'
    )
    config = {
        'model': {
            'type': 'pcaicp_pointnet',
            'assembled': True,
            'pointnet_checkpoint': pointnet_ckpt,
        },
        'data': {
            'global_scale': 0.08075978808631606,
            'n_points': 2048,
            'train_ratio': 0.8,
            'training_dataset_path': str(get_training_dataset_path()),
        },
        'seed': 42,
    }
    with open(session_dir / 'config.yaml', 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=True)

    # Copy dataset.json from pointnet session (same train/val split)
    src_dataset = sessions_dir / pointnet_session_id / 'data' / 'dataset.json'
    if src_dataset.exists():
        shutil.copy2(src_dataset, session_dir / 'data' / 'dataset.json')

    summary = {
        'session_id': gpca_session_id,
        'model_type': 'pcaicp_pointnet',
        'assembled': True,
        'pointnet_session': pointnet_session_id,
        'data_percent': 1.0,
        'train_samples': 7255,
        'val_samples': 1805,
    }
    with open(session_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"Created gPCA session: {session_dir}")
    return session_dir


def main():
    create_gpca_session()


if __name__ == '__main__':
    main()
