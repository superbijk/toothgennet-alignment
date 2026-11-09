#!/usr/bin/env python3
"""
Training script for ToothGenNet Alignment.

Session Structure:
    instance/sessions/
    └── 20251228_143109__data_080_pct/
        ├── config.yaml              # Training config
        ├── metrics.csv              # Step-by-step metrics (train + eval)
        ├── summary.json             # Final summary
        ├── checkpoints/             # Model checkpoints
        │   ├── step_000000.pt
        │   ├── step_000200.pt
        │   └── ...
        └── data/
            └── dataset.json         # Unified split info (entire/train/val)

Usage:
    # Step-mode training (default: 4000 steps)
    python -m models.training.train --step-mode --data-percent 0.8 --session-name data_080_pct

    # Continue training from checkpoint
    python -m models.training.train --continue-training --session 20251228_143109__data_080_pct --total-steps 6000

    # Epoch-based training (legacy)
    python -m models.training.train --epochs 30

    # Resume from specific checkpoint
    python -m models.training.train --resume instance/sessions/20251228_143109/checkpoints/step_002000.pt
"""

import os
import sys
import argparse
import yaml
import shutil
import csv
import json
import math
import time
from pathlib import Path
from typing import Tuple, Dict, Optional
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau, LambdaLR


class StepPlateauScheduler:
    """Plateau scheduler that operates on steps instead of epochs.

    Reduces LR when loss doesn't improve for `patience` steps.
    """
    def __init__(self, optimizer, patience=5000, factor=0.5, min_lr=1e-5, threshold=1e-4):
        self.optimizer = optimizer
        self.patience = patience
        self.factor = factor
        self.min_lr = min_lr
        self.threshold = threshold

        self.best_loss = float('inf')
        self.steps_since_improvement = 0
        self.num_reductions = 0

    def step(self, loss):
        """Call after each training step with current loss."""
        # Check if loss improved significantly
        if loss < self.best_loss * (1 - self.threshold):
            self.best_loss = loss
            self.steps_since_improvement = 0
        else:
            self.steps_since_improvement += 1

        # Reduce LR if no improvement for patience steps
        if self.steps_since_improvement >= self.patience:
            for param_group in self.optimizer.param_groups:
                old_lr = param_group['lr']
                new_lr = max(old_lr * self.factor, self.min_lr)
                if new_lr < old_lr:
                    param_group['lr'] = new_lr
                    self.num_reductions += 1
            self.steps_since_improvement = 0
            self.best_loss = loss  # Reset best to current

    def get_last_lr(self):
        return [pg['lr'] for pg in self.optimizer.param_groups]

    def state_dict(self):
        return {
            'best_loss': self.best_loss,
            'steps_since_improvement': self.steps_since_improvement,
            'num_reductions': self.num_reductions,
        }

    def load_state_dict(self, state_dict):
        self.best_loss = state_dict['best_loss']
        self.steps_since_improvement = state_dict['steps_since_improvement']
        self.num_reductions = state_dict['num_reductions']
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from alignment.models.networks import build_model, CLASSICAL_MODELS, is_classical
from alignment.models.losses import AlignmentLoss
from alignment.models.training.dataset import (
    PairedAlignmentDataset,
    create_stratified_dataloaders,
    create_stratified_split,
    DEFAULT_GLOBAL_SCALE,
)
from alignment.utils.preprocessing import fdi_to_pair_class, subsample_points


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_device(config: dict) -> torch.device:
    """Setup compute device."""
    if config['device']['cuda'] and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using CUDA: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    return device


def create_model(config: dict, device: torch.device) -> nn.Module:
    """Create alignment model using build_model factory.

    Supports multiple model types via config['model']['type']:
    - 'pointnet' (or 'v1'): PointNet encoder
    - 'pointnet2' (or 'v2'): PointNet++ encoder
    - 'pointnetvae' (or 'v3'): Probabilistic VAE model

    Note: Model no longer handles preprocessing.
    Use PairedAlignmentDataset.preprocess_batch() for preprocessing.
    """
    model_config = config.get('model', {})
    model_type = model_config.get('type', 'pointnet')

    # Build kwargs, include model-specific params
    build_kwargs = dict(
        feature_dim=model_config.get('feature_dim', 1024),
        dropout=model_config.get('dropout', 0.3),
        use_6d_rotation=model_config.get('use_6d_rotation', True),
        num_classes=model_config.get('num_classes', 7),
        class_embedding_dim=model_config.get('class_embedding_dim', 64),
    )
    # PointNetLK-specific: iterative refinement config
    if model_type == 'pointnetlk':
        build_kwargs['max_iter'] = model_config.get('max_iter', model_config.get('n_iters', 10))
        build_kwargs['delta'] = model_config.get('delta', 1.0e-2)
        build_kwargs['learn_delta'] = model_config.get('learn_delta', False)

    # Hybrid models need templates at construction time
    if model_type in ('pointnet_icppca', 'pointnet_icppca_correction', 'pcaicp_pointnet_refine'):
        from alignment.utils.data import load_all_templates
        n_pts = config['data'].get('n_points', 2048)
        build_kwargs['templates'] = load_all_templates(n_points=n_pts)
        print(f"  Loaded templates for hybrid model: {sorted(build_kwargs['templates'].keys())}")

    # Pass stage1_checkpoint for correction model
    if model_type in ('pointnet_icppca_correction', 'pcaicp_pointnet_refine'):
        build_kwargs['stage1_checkpoint'] = model_config.get('stage1_checkpoint')

    model = build_model(model_type=model_type, **build_kwargs)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Created model: {model_type} ({param_count:,} parameters)")

    return model.to(device)


def create_optimizer(model: nn.Module, config: dict) -> torch.optim.Optimizer:
    """Create optimizer."""
    return AdamW(
        model.parameters(),
        lr=config['training']['lr'],
        weight_decay=config['training']['weight_decay'],
    )


def create_scheduler(optimizer: torch.optim.Optimizer, config: dict, epochs: int):
    """Create learning rate scheduler."""
    sched_config = config['training']['scheduler']
    sched_type = sched_config['type']

    if sched_type == 'cosine':
        return CosineAnnealingLR(optimizer, T_max=epochs)
    elif sched_type == 'step':
        return StepLR(optimizer, step_size=sched_config['step_size'], gamma=sched_config['gamma'])
    elif sched_type == 'plateau':
        return ReduceLROnPlateau(
            optimizer,
            mode='min',
            patience=sched_config['patience'],
            factor=sched_config['factor'],
            min_lr=sched_config.get('min_lr', 1e-6),
        )
    elif sched_type == 'step_plateau':
        # Step-based plateau scheduler (patience in steps, not epochs)
        return StepPlateauScheduler(
            optimizer,
            patience=sched_config.get('patience', 5000),
            factor=sched_config.get('factor', 0.5),
            min_lr=sched_config.get('min_lr', 1e-5),
            threshold=sched_config.get('threshold', 1e-4),
        )
    else:
        raise ValueError(f"Unknown scheduler type: {sched_type}")


def create_loss_fn(config: dict):
    """Create loss function based on config."""
    loss_type = config['loss'].get('type', 'alignment')

    if loss_type == 'composition':
        from alignment.models.losses.composition import CompositionLoss
        return CompositionLoss(
            monitor_cd=config['loss'].get('monitor_cd', True),
        )
    elif loss_type == 'pointnetlk_official':
        from alignment.models.losses.composition import PointNetLKOfficialLoss
        return PointNetLKOfficialLoss(
            monitor_cd=config['loss'].get('monitor_cd', True),
        )
    else:
        return AlignmentLoss(
            rotation_weight=config['loss'].get('rotation_weight', 1.0),
            translation_weight=config['loss'].get('translation_weight', 1.0),
            use_cd=config['loss'].get('use_cd', True),
        )


class CheckpointManager:
    """Manages training sessions with organized folder structure.

    Structure:
        sessions/
        └── 20251228_135741__data_080_pct/
            ├── config.yaml              # Training config (at root)
            ├── metrics.csv              # Step-by-step metrics
            ├── summary.json             # Final summary
            ├── checkpoints/             # Model checkpoints
            │   ├── step_000000.pt
            │   ├── step_000200.pt
            │   └── best.pt
            └── data/                    # Dataset metadata
                └── dataset.json         # Unified split info
    """

    def __init__(self, base_dir: str, session_id: str = None, session_suffix: str = None):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

        if session_id:
            # Resuming existing session
            self.session_id = session_id
        else:
            # New session: datetime prefix + optional suffix
            self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            if session_suffix:
                # Clean suffix: replace spaces with underscores, remove special chars
                clean_suffix = session_suffix.replace(' ', '_').replace('-', '_')
                clean_suffix = ''.join(c for c in clean_suffix if c.isalnum() or c == '_')
                self.session_id = f"{self.session_id}__{clean_suffix}"

        self.session_dir = self.base_dir / self.session_id
        self.session_dir.mkdir(parents=True, exist_ok=True)

        # Create subdirectories
        self.checkpoints_dir = self.session_dir / "checkpoints"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir = self.session_dir / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir = self.session_dir / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        self.best_loss = float('inf')
        self.best_epoch = 0
        self.best_step = 0

    def save_config(self, config: dict):
        """Save config to session folder."""
        config_path = self.session_dir / "config.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)

    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler,
        epoch: int,
        train_loss: float,
        val_loss: float,
        config: dict,
    ) -> Path:
        """Save checkpoint for this epoch."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'config': config,
            'session_id': self.session_id,
        }

        # Save epoch checkpoint to checkpoints subdirectory
        epoch_path = self.checkpoints_dir / f"epoch_{epoch:03d}.pt"
        torch.save(checkpoint, epoch_path)

        # Update best if needed
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.best_epoch = epoch
            best_path = self.checkpoints_dir / "best.pt"
            shutil.copy(epoch_path, best_path)
            return epoch_path, True

        return epoch_path, False

    def save_step_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler,
        step: int,
        epoch: int,
        train_loss: float,
        val_loss: float,
        val_cd: float,
        config: dict,
        data_percent: float = None,
    ) -> Tuple[Path, bool]:
        """Save checkpoint with step-based naming (step_XXXXXX.pt)."""
        checkpoint = {
            'step': step,
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_cd': val_cd,
            'config': config,
            'session_id': self.session_id,
            'data_percent': data_percent,
        }

        # Save step checkpoint to checkpoints subdirectory
        step_path = self.checkpoints_dir / f"step_{step:06d}.pt"
        torch.save(checkpoint, step_path)

        # Update best if needed (based on val_loss)
        is_best = False
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.best_step = step
            self.best_epoch = epoch
            best_path = self.checkpoints_dir / "best.pt"
            shutil.copy(step_path, best_path)
            is_best = True

        return step_path, is_best

    def save_train_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler,
        step: int,
        epoch: int,
        train_loss: float,
        train_cd: float,
        config: dict,
        data_percent: float = None,
    ) -> Path:
        """Save training checkpoint (no validation metrics)."""
        checkpoint = {
            'step': step,
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'train_loss': train_loss,
            'train_cd': train_cd,
            'config': config,
            'session_id': self.session_id,
            'data_percent': data_percent,
        }

        # Save step checkpoint to checkpoints subdirectory
        step_path = self.checkpoints_dir / f"step_{step:06d}.pt"
        torch.save(checkpoint, step_path)

        return step_path

    def get_metrics_summary(self) -> str:
        """Get summary of all epochs in this session."""
        lines = []
        for ckpt_path in sorted(self.checkpoints_dir.glob("epoch_*.pt")):
            try:
                ckpt = torch.load(ckpt_path, map_location='cpu')
                epoch = ckpt['epoch']
                train_loss = ckpt.get('train_loss', 0)
                val_loss = ckpt.get('val_loss', 0)
                is_best = epoch == self.best_epoch
                marker = " [BEST]" if is_best else ""
                lines.append(f"  Epoch {epoch:3d}: Train={train_loss:.6f}, Val={val_loss:.6f}{marker}")
            except Exception:
                pass
        return "\n".join(lines)

    @classmethod
    def find_latest_session(cls, base_dir: str) -> str:
        """Find the most recent session folder."""
        base_dir = Path(base_dir)
        if not base_dir.exists():
            return None

        sessions = sorted([
            d for d in base_dir.iterdir()
            if d.is_dir() and d.name[0].isdigit()
        ], key=lambda x: x.name, reverse=True)

        return sessions[0].name if sessions else None

    @classmethod
    def find_latest_checkpoint(cls, base_dir: str, session_id: str = None) -> Path:
        """Find the latest checkpoint file."""
        base_dir = Path(base_dir)

        if session_id:
            session_dir = base_dir / session_id
        else:
            latest_session = cls.find_latest_session(base_dir)
            if not latest_session:
                return None
            session_dir = base_dir / latest_session

        if not session_dir.exists():
            return None

        # Look in checkpoints subdirectory
        checkpoints_dir = session_dir / "checkpoints"
        if not checkpoints_dir.exists():
            # Fall back to old structure for compatibility
            checkpoints_dir = session_dir

        # Prefer best.pt, otherwise latest epoch/step
        best_path = checkpoints_dir / "best.pt"
        if best_path.exists():
            return best_path

        # Try epoch files first, then step files
        epoch_files = sorted(checkpoints_dir.glob("epoch_*.pt"), reverse=True)
        if epoch_files:
            return epoch_files[0]

        step_files = sorted(checkpoints_dir.glob("step_*.pt"), reverse=True)
        return step_files[0] if step_files else None

    @classmethod
    def list_sessions(cls, base_dir: str) -> list:
        """List all training sessions with their stats."""
        base_dir = Path(base_dir)
        if not base_dir.exists():
            return []

        sessions = []
        for session_dir in sorted(base_dir.iterdir(), reverse=True):
            if not session_dir.is_dir() or not session_dir.name[0].isdigit():
                continue

            info = {'session_id': session_dir.name, 'epochs': 0, 'best_loss': None}

            # Look in checkpoints subdirectory
            checkpoints_dir = session_dir / "checkpoints"
            if not checkpoints_dir.exists():
                checkpoints_dir = session_dir  # Fall back to old structure

            # Count epochs/steps
            epoch_files = list(checkpoints_dir.glob("epoch_*.pt"))
            step_files = list(checkpoints_dir.glob("step_*.pt"))
            info['epochs'] = len(epoch_files)
            info['steps'] = len(step_files)

            # Get best loss from checkpoints subdirectory
            best_path = checkpoints_dir / "best.pt"
            if best_path.exists():
                try:
                    ckpt = torch.load(best_path, map_location='cpu')
                    info['best_loss'] = ckpt.get('val_loss')
                    info['best_epoch'] = ckpt.get('epoch')
                    info['best_step'] = ckpt.get('step')
                except Exception:
                    pass

            sessions.append(info)

        return sessions


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: AlignmentLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    config: dict,
) -> dict:
    """Train for one epoch.

    Uses PairedAlignmentDataset.preprocess_batch() for preprocessing.
    """
    model.train()
    global_scale = config['data'].get('global_scale', DEFAULT_GLOBAL_SCALE)

    total_loss = 0.0
    loss_components = {'chamfer': 0.0, 'quat_reg': 0.0, 'trans_reg': 0.0, 'rot_reg': 0.0}
    n_batches = 0

    pbar = tqdm(dataloader, desc='Training', leave=False)
    for batch in pbar:
        # =================================================================
        # PURE SYNTHETIC SUPERVISION: Use TARGET as base
        # =================================================================
        # Center target at origin to match inference distribution.
        # Inference: raw → preprocess_batch → centroid at origin
        # Training: target → center → centroid at origin (same!)
        # =================================================================
        target = batch['target_points'].to(device)  # (B, N, 3) canonical
        aug_rotation = batch['aug_rotation'].to(device)  # (B, 3, 3)
        aug_translation = batch['aug_translation'].to(device)  # (B, 3)
        class_idx = batch['class_idx'].to(device)  # (B,) tooth class indices

        # =================================================================
        # NAMING: y = target (canonical), x = simulated input (centered + rotated)
        # =================================================================
        y = target  # (B, N, 3) canonical at original position
        y_centroid = y.mean(dim=1, keepdim=True)  # (B, 1, 3)

        # Simulate input: center y, then rotate
        # x = (y - centroid) @ R_aug^T  →  x is centered at origin, rotated
        x = torch.bmm(y - y_centroid, aug_rotation.transpose(1, 2))

        # Forward pass: model(x, class_idx) → predict transform to canonical
        result = model(x, class_idx)
        pred_points = result['aligned']
        pred_R = result['rotation_matrix']
        pred_t = result['translation']

        # =================================================================
        # SUPERVISION: x → y requires:
        #   y = x @ R_aug + centroid(y)
        # Model applies: aligned = x @ R_pred^T + t_pred
        # So: R_pred^T = R_aug → R_pred = R_aug^T, t_pred = centroid(y)
        # =================================================================
        target_R = aug_rotation.transpose(1, 2)  # R_pred = R_aug^T
        target_t = y_centroid.squeeze(1)  # t_pred = centroid of y

        # Compute loss with transformation supervision
        loss, loss_dict = criterion(
            pred_points, y,  # Compare aligned to original target y
            pred_R=pred_R, target_R=target_R,
            pred_t=pred_t, target_t=target_t
        )

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        if config['training']['grad_clip'] > 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                config['training']['grad_clip']
            )

        optimizer.step()

        # Accumulate
        total_loss += loss.item()
        for k in loss_components:
            if k in loss_dict:
                loss_components[k] += loss_dict[k]
        n_batches += 1

        # Update progress bar (handle both MSE and Chamfer keys)
        loss_value = loss_dict.get('chamfer', 0.0)
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'metric': f"{loss_value:.4f}",
        })

    # Average losses
    avg_loss = total_loss / n_batches
    avg_components = {k: v / n_batches for k, v in loss_components.items()}

    return {'total': avg_loss, **avg_components}


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: AlignmentLoss,
    device: torch.device,
    config: dict,
) -> dict:
    """Validate model.

    For validation, no augmentation is applied (aug_rotation is identity).
    Uses PairedAlignmentDataset.preprocess_batch() for preprocessing.
    """
    model.train(False)  # Inference mode
    global_scale = config['data'].get('global_scale', DEFAULT_GLOBAL_SCALE)

    total_loss = 0.0
    total_cd = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Validation', leave=False):
            # =================================================================
            # PURE SYNTHETIC SUPERVISION: Use TARGET as base (same as training)
            # =================================================================
            # Center target at origin to match inference distribution.
            # Inference: raw → preprocess_batch → centroid at origin
            # Validation: target → center → centroid at origin (same!)
            # =================================================================
            target = batch['target_points'].to(device)  # (B, N, 3) canonical
            # For validation, aug_rotation is identity (no augmentation)
            aug_rotation = batch['aug_rotation'].to(device)
            aug_translation = batch['aug_translation'].to(device)
            class_idx = batch['class_idx'].to(device)  # (B,) tooth class indices

            # =================================================================
            # NAMING: y = target (canonical), x = simulated input (centered + rotated)
            # =================================================================
            y = target  # (B, N, 3) canonical at original position
            y_centroid = y.mean(dim=1, keepdim=True)  # (B, 1, 3)

            # Simulate input: center y, then rotate (identity for validation)
            x = torch.bmm(y - y_centroid, aug_rotation.transpose(1, 2))

            # Forward pass: model(x, class_idx) → aligned
            result = model(x, class_idx)
            pred_points = result['aligned']
            pred_R = result['rotation_matrix']
            pred_t = result['translation']

            # =================================================================
            # SUPERVISION: For validation (identity rotation):
            # target_R = I, target_t = centroid(y)
            # =================================================================
            target_R = aug_rotation.transpose(1, 2)  # I^T = I for validation
            target_t = y_centroid.squeeze(1)  # t_pred = centroid of y

            # Compute loss with transformation supervision
            loss, loss_dict = criterion(
                pred_points, y,  # Compare aligned to original target y
                pred_R=pred_R, target_R=target_R,
                pred_t=pred_t, target_t=target_t
            )

            total_loss += loss.item()
            # Handle both MSE and Chamfer keys
            total_cd += loss_dict.get('chamfer', 0.0)
            n_batches += 1

    return {
        'total': total_loss / n_batches,
        'metric': total_cd / n_batches,  # Renamed from 'chamfer' to be generic
    }


def _validate_at_checkpoint(model, val_loader, templates, device, global_scale,
                            n_val_samples=100):
    """Quick validation at checkpoint save.

    Runs on a small subset of val samples with random SO(3) augmentation.
    Returns dict with cd_target, cd_template, rotation_error_deg (means).
    """
    from alignment.utils.preprocessing import subsample_points, PAIR_CLASS_TO_IDX
    from alignment.utils.metrics import compute_chamfer_numpy
    from alignment.utils.registration import random_so3_rotation
    from alignment.models.training.dataset import PairedAlignmentDataset

    was_training = model.training
    model.train(False)

    cd_targets, cd_templates, rot_errors = [], [], []
    count = 0

    try:
        for batch in val_loader:
            if count >= n_val_samples:
                break

            source_raw = batch['source_points']
            target = batch['target_points']
            pair_classes = batch['pair_class']
            is_left = batch['is_left']
            B = source_raw.shape[0]

            source_pp = PairedAlignmentDataset.preprocess_batch(
                source_raw, is_left, global_scale)

            for i in range(B):
                if count >= n_val_samples:
                    break

                pts = source_pp[i]
                tgt = target[i]
                pc = pair_classes[i]

                R_aug = torch.from_numpy(random_so3_rotation()).float()
                pts_aug = pts @ R_aug.T

                class_idx = PAIR_CLASS_TO_IDX.get(pc, 0)

                with torch.no_grad():
                    inp = pts_aug.unsqueeze(0).to(device)
                    cidx = torch.tensor([class_idx], dtype=torch.long,
                                        device=device)
                    result = model(inp, cidx)
                    aligned = result['aligned'].squeeze(0).cpu().numpy()
                    R_pred = result['rotation_matrix'].squeeze(0).cpu().numpy()

                tgt_np = tgt.numpy()
                cd_targets.append(compute_chamfer_numpy(aligned, tgt_np))

                template = templates.get(pc)
                if template is not None:
                    tsub = subsample_points(template, aligned.shape[0], seed=42)
                    cd_templates.append(compute_chamfer_numpy(aligned, tsub))

                R_composed = R_pred @ R_aug.numpy()
                trace = np.clip((np.trace(R_composed) - 1) / 2, -1, 1)
                rot_errors.append(np.degrees(np.arccos(trace)))

                count += 1
    except Exception as e:
        print(f"  Validation error: {e}")

    if was_training:
        model.train(True)

    if not cd_targets:
        return None

    return {
        'cd_target': float(np.mean(cd_targets)),
        'cd_template': float(np.mean(cd_templates)) if cd_templates else 0.0,
        'rotation_error_deg': float(np.mean(rot_errors)) if rot_errors else 0.0,
    }


def train_step_mode(
    config: dict,
    args: argparse.Namespace,
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    criterion: AlignmentLoss,
    device: torch.device,
    ckpt_manager: 'CheckpointManager',
    split_info: Dict,
    resume_info: Optional[Dict] = None,
    val_loader: Optional[DataLoader] = None,
):
    """
    Step-based training for data scaling experiments.

    Training only - NO validation during training.
    Saves checkpoints every N steps (step_XXXXXX.pt), logs to metrics.csv.
    Validation is done separately via eval.py.
    """
    total_steps = args.total_steps
    save_every = args.save_every_steps
    log_every = args.log_every_steps
    data_percent = args.data_percent or 1.0

    steps_per_epoch = len(train_loader)
    epochs_needed = math.ceil(total_steps / steps_per_epoch)

    # Check if resuming from a step checkpoint
    is_resuming = resume_info is not None and resume_info.get('is_step_mode', False)
    start_step = resume_info['start_step'] if is_resuming else 0

    print(f"\nStep-mode training (no validation):")
    print(f"  Total steps: {total_steps}")
    print(f"  Steps per epoch: {steps_per_epoch}")
    print(f"  Epochs needed: {epochs_needed}")
    print(f"  Save every: {save_every} steps")
    print(f"  Log every: {log_every} steps")
    print(f"  Data percent: {data_percent * 100:.0f}%")
    print(f"  Train samples: {split_info['train_total']}")
    if is_resuming:
        print(f"  Resuming from step: {start_step}")

    # Initialize metrics CSV and log file
    metrics_path = ckpt_manager.session_dir / "metrics.csv"
    log_path = ckpt_manager.logs_dir / "training.log"

    # Helper to log to both console and file with timestamp
    def log(msg):
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_msg = f"[{timestamp}] {msg}"
        print(log_msg)
        with open(log_path, 'a') as f:
            f.write(log_msg + '\n')

    if not is_resuming:
        # Save unified dataset.json to data/ subdirectory
        dataset_path = save_dataset_metadata(ckpt_manager.data_dir, split_info)
        print(f"  Dataset saved: {dataset_path.name}")

        # Initialize metrics CSV (with type column for train/eval)
        # cd_target: CD against per-sample target (ground truth)
        # cd_template: CD against canonical template (for comparison)
        with open(metrics_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['step', 'epoch', 'split', 'type', 'loss', 'cd_target', 'cd_template', 'lr', 'time_sec', 'rotation_error_deg'])

    # Training state
    global_step = start_step
    best_train_loss = float('inf')
    start_time = time.time()

    # Save step 0 only if starting fresh
    if not is_resuming:
        print("\nSaving step 0 (initial state)...")
        ckpt_path = ckpt_manager.save_train_checkpoint(
            model, optimizer, scheduler,
            step=0, epoch=0,
            train_loss=0.0, train_cd=0.0,
            config=config, data_percent=data_percent,
        )
        print(f"  Saved: {ckpt_path.name}")

        # Log step 0 to metrics
        with open(metrics_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([0, 0, data_percent, 'train', 0.0, 0.0, 0.0, optimizer.param_groups[0]['lr'], 0.0, ''])

    print(f"\nStarting training for {total_steps} steps (from step {global_step})...")
    print("=" * 60)

    # Training loop
    epoch = 0
    done = False
    running_loss = 0.0
    running_cd_target = 0.0
    running_cd_template = 0.0
    running_count = 0
    last_logged_cd_target = 0.0  # Track last CD before reset
    last_logged_cd_template = 0.0

    global_scale = config['data'].get('global_scale', DEFAULT_GLOBAL_SCALE)

    # Load templates for cd_template computation
    from alignment.utils.data import load_all_templates
    n_points = config['data'].get('n_points', 2048)
    templates = load_all_templates(n_points=n_points)
    print(f"  Loaded templates for dual CD: {sorted(templates.keys())}")

    # PointNetLK: use class template as training target (not per-sample target)
    # LK solver aligns input toward template buffers, so T_gt must also target template
    model_type = config.get('model', {}).get('type', 'pointnet')
    is_pointnetlk = (model_type == 'pointnetlk')
    if is_pointnetlk:
        template_tensors = {}
        for pc, pts in templates.items():
            template_tensors[pc] = torch.from_numpy(pts).float().to(device)
        print(f"  PointNetLK: using TEMPLATE as training target (not per-sample)")

    while not done:
        epoch += 1
        model.train()

        for batch in train_loader:
            target = batch['target_points'].to(device)  # (B, N, 3) canonical
            class_idx = batch['class_idx'].to(device)  # (B,) tooth class indices

            # =================================================================
            # Check if using pre-aligned source (ICPPCA) or synthetic supervision
            # =================================================================
            if 'source_points' in batch:
                # =============================================================
                # ICPPCA MODE: source is PCA-ICP pre-aligned, learn residual
                #
                # x: (B, N, 3) pre-aligned source, range ~[-0.5, 0.6], close to target
                # y: (B, N, 3) canonical target, range ~[-0.5, 0.6]
                # T_gt: (B, 4, 4) residual correction (pre-aligned → target)
                #       near identity: R ≈ I (~1-2° rotation), t ≈ 0 (~0.005)
                #       computed from: T_stored @ inv(T_preprocess) @ inv(T_icppca)
                # T_pred: (B, 4, 4) NN predicted residual correction
                #
                # Composition loss: ||T_pred @ T_gt^{-1} - I||² → 0
                # =============================================================
                x = batch['source_points'].to(device)
                y = target
                T_gt = batch['T_gt'].to(device)  # (B, 4, 4) residual correction

                result = model(x, class_idx)
                pred_points = result['aligned']
                T_pred = result['transform']  # (B, 4, 4)

                loss, loss_dict = criterion(pred_points, y, T_pred=T_pred, T_gt=T_gt)
            else:
                # STANDARD MODE: synthetic supervision using rotated target
                aug_rotation = batch['aug_rotation'].to(device)  # (B, 3, 3)

                # For PointNetLK: use class template as y (LK solver aligns to template)
                if is_pointnetlk:
                    pair_classes_batch = batch.get('pair_class', [])
                    y = torch.stack([template_tensors[pc] for pc in pair_classes_batch], dim=0)
                else:
                    y = target
                y_centroid = y.mean(dim=1, keepdim=True)

                # Simulate input: center y, then rotate
                x = torch.bmm(y - y_centroid, aug_rotation.transpose(1, 2))

                # Forward pass
                result = model(x, class_idx)
                pred_points = result['aligned']
                pred_R = result['rotation_matrix']
                pred_t = result['translation']

                # Supervision: R_pred = R_aug^T, t_pred = centroid(y)
                target_R = aug_rotation.transpose(1, 2)
                target_t = y_centroid.squeeze(1)

                # Compute loss — supports composition, official PointNetLK, and R/t MSE modes
                from alignment.models.losses.composition import CompositionLoss, PointNetLKOfficialLoss
                if isinstance(criterion, (CompositionLoss, PointNetLKOfficialLoss)):
                    # Build 4x4 transforms for composition loss
                    B_size = target_R.shape[0]
                    T_gt_full = torch.eye(4, device=device).unsqueeze(0).expand(B_size, -1, -1).clone()
                    T_gt_full[:, :3, :3] = target_R
                    T_gt_full[:, :3, 3] = target_t

                    # For 3-stage models: use residual T_gt (Stage 3 only)
                    # T_gt_residual = T_gt_full @ inv(T_stage12)
                    if 'transform_stage3' in result and 'transform_stage12' in result:
                        T_pred = result['transform_stage3']
                        T_stage12 = result['transform_stage12']
                        T_gt = torch.bmm(T_gt_full, torch.linalg.inv(T_stage12))
                    else:
                        T_pred = result.get('transform')
                        T_gt = T_gt_full
                    # Pass feature_residual for official PointNetLK loss
                    feat_r = result.get('feature_residual')
                    if isinstance(criterion, PointNetLKOfficialLoss) and feat_r is not None:
                        loss, loss_dict = criterion(pred_points, y, T_pred=T_pred, T_gt=T_gt, feature_residual=feat_r)
                    else:
                        loss, loss_dict = criterion(pred_points, y, T_pred=T_pred, T_gt=T_gt)
                else:
                    loss, loss_dict = criterion(
                        pred_points, y,
                        pred_R=pred_R, target_R=target_R,
                        pred_t=pred_t, target_t=target_t
                    )

            # Backward pass
            optimizer.zero_grad()
            loss.backward()

            if config['training']['grad_clip'] > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    config['training']['grad_clip']
                )

            optimizer.step()

            # Step-based scheduler: update every step
            if isinstance(scheduler, StepPlateauScheduler):
                scheduler.step(loss.item())

            global_step += 1
            running_loss += loss.item()
            # cd_target: CD against per-sample target
            if is_pointnetlk:
                # For PointNetLK, loss_dict['chamfer'] is CD to template (y=template).
                # Compute CD to per-sample target separately for cross-model comparison.
                with torch.no_grad():
                    from alignment.models.losses.chamfer import chamfer_distance as cd_fn
                    cd_target = cd_fn(pred_points, target).item()
            else:
                cd_target = loss_dict.get('chamfer', 0.0)
            running_cd_target += cd_target

            # cd_template: CD against canonical template
            # Get batch templates based on pair_class
            with torch.no_grad():
                batch_cd_template = 0.0
                pair_classes = batch.get('pair_class', [])
                if len(pair_classes) > 0 and len(pair_classes) == pred_points.shape[0]:
                    for i, pc in enumerate(pair_classes):
                        if pc in templates:
                            template_pts = torch.from_numpy(templates[pc]).float().to(device)
                            # Compute CD for this sample
                            aligned_i = pred_points[i]  # (N, 3)
                            diff1 = (aligned_i.unsqueeze(0) - template_pts.unsqueeze(1)).pow(2).sum(dim=2)
                            diff2 = (template_pts.unsqueeze(0) - aligned_i.unsqueeze(1)).pow(2).sum(dim=2)
                            cd_i = diff1.min(dim=1)[0].mean() + diff2.min(dim=1)[0].mean()
                            batch_cd_template += cd_i.item()
                    batch_cd_template /= len(pair_classes)
                else:
                    batch_cd_template = cd_target  # Fallback
            running_cd_template += batch_cd_template
            running_count += 1

            # Log every N steps (clean output, no progress bar)
            if global_step % log_every == 0:
                avg_loss = running_loss / running_count
                avg_cd_target = running_cd_target / running_count
                avg_cd_template = running_cd_template / running_count
                elapsed = time.time() - start_time
                current_lr = optimizer.param_groups[0]['lr']
                step_time = elapsed / global_step if global_step > 0 else 0
                step_width = len(str(total_steps))

                log(f"Step {global_step:>{step_width}}/{total_steps} | "
                    f"Loss: {avg_loss:.6f} | CD(t): {avg_cd_target:.6f} | CD(T): {avg_cd_template:.6f} | "
                    f"LR: {current_lr:.6f} | {step_time:.2f}s/step")

            # Save checkpoint every N steps
            if global_step % save_every == 0:
                elapsed = time.time() - start_time
                avg_loss = running_loss / running_count
                avg_cd_target = running_cd_target / running_count
                avg_cd_template = running_cd_template / running_count
                current_lr = optimizer.param_groups[0]['lr']

                # Save checkpoint
                ckpt_path = ckpt_manager.save_train_checkpoint(
                    model, optimizer, scheduler,
                    step=global_step, epoch=epoch,
                    train_loss=avg_loss, train_cd=avg_cd_target,
                    config=config, data_percent=data_percent,
                )

                # Log train row to CSV
                with open(metrics_path, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        global_step, epoch, data_percent, 'train', avg_loss,
                        avg_cd_target, avg_cd_template, current_lr, elapsed, ''
                    ])

                # Run validation at checkpoint save
                val_metrics = _validate_at_checkpoint(
                    model, val_loader, templates, device, global_scale,
                    n_val_samples=100,
                ) if val_loader is not None else None
                if val_metrics:
                    with open(metrics_path, 'a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            global_step, epoch, data_percent, 'val', '',
                            val_metrics['cd_target'], val_metrics['cd_template'],
                            '', '', val_metrics['rotation_error_deg'],
                        ])

                # Track best training loss
                if avg_loss < best_train_loss:
                    best_train_loss = avg_loss

                log(f"  Checkpoint: {ckpt_path.name}"
                    + (f" | Val CD(t)={val_metrics['cd_target']:.6f}"
                       f" Rot={val_metrics['rotation_error_deg']:.1f}deg"
                       if val_metrics else ""))

                # Save last CD before reset
                if running_count > 0:
                    last_logged_cd_target = running_cd_target / running_count
                    last_logged_cd_template = running_cd_template / running_count

                # Reset running metrics for next interval
                running_loss = 0.0
                running_cd_target = 0.0
                running_cd_template = 0.0
                running_count = 0

            # Check if done
            if global_step >= total_steps:
                done = True
                break

        # Step scheduler at end of epoch (skip for step-based schedulers)
        if isinstance(scheduler, StepPlateauScheduler):
            pass  # Already stepped per-step above
        elif isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(running_loss / running_count if running_count > 0 else 0)
        else:
            scheduler.step()

        # Save transform cache at end of epoch (for HybridAlignmentDataset)
        dataset = train_loader.dataset
        if hasattr(dataset, 'save_cache'):
            dataset.save_cache()

    # Save summary.json
    total_time = time.time() - start_time
    final_loss = running_loss / running_count if running_count > 0 else 0.0
    final_cd_target = running_cd_target / running_count if running_count > 0 else last_logged_cd_target
    final_cd_template = running_cd_template / running_count if running_count > 0 else last_logged_cd_template

    # Read last val row from metrics.csv for summary
    last_val = None
    best_val_cd = float('inf')
    best_val_step = None
    try:
        import csv as csv_mod
        with open(metrics_path, 'r', newline='') as mf:
            reader = csv_mod.DictReader(mf)
            for row in reader:
                if row.get('type') == 'val':
                    last_val = row
                    cd = float(row.get('cd_target', 'inf') or 'inf')
                    if cd < best_val_cd:
                        best_val_cd = cd
                        best_val_step = int(float(row.get('step', 0)))
    except Exception:
        pass

    summary = {
        'session_id': ckpt_manager.session_id,
        'data_percent': data_percent,
        'train_samples': split_info['train_total'],
        'val_samples': split_info['val_total'],
        'batch_size': config['training']['batch_size'],
        'steps_per_epoch': steps_per_epoch,
        'total_steps': total_steps,
        'total_epochs': epoch,
        'final_train_loss': final_loss,
        'final_train_cd_target': final_cd_target,
        'final_train_cd_template': final_cd_template,
        'best_train_loss': best_train_loss,
        'training_time_sec': total_time,
        'optimizer': 'AdamW',
        'lr': config['training']['lr'],
        'scheduler': config['training']['scheduler']['type'],
    }

    if last_val:
        try:
            summary['final_val_cd_target'] = float(last_val.get('cd_target', 0))
            summary['final_val_cd_template'] = float(last_val.get('cd_template', 0))
            summary['final_val_rotation_error_deg'] = float(
                last_val.get('rotation_error_deg', 0))
        except (ValueError, TypeError):
            pass
    if best_val_step is not None and best_val_cd < float('inf'):
        summary['best_val_cd_target'] = best_val_cd
        summary['best_val_step'] = best_val_step

    summary_path = ckpt_manager.session_dir / "summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"\nSession: {ckpt_manager.session_id}")
    print(f"Final train CD (target): {final_cd_target:.6f}")
    print(f"Final train CD (template): {final_cd_template:.6f}")
    print(f"Total training time: {total_time:.1f}s")
    print(f"\nFiles saved:")
    print(f"  - {metrics_path.name}")
    print(f"  - {summary_path.name}")
    print(f"  - data/dataset.json")

    # Auto-generate eval pkls (per-sample evaluation data)
    print(f"\nGenerating per-sample evaluation data...")
    try:
        from alignment.scripts.analysis_model.evaluate_session import evaluate_session
        evaluate_session(ckpt_manager.session_dir, datasets=['train', 'val'], force=True)
        print(f"  eval_train.pkl + eval_val.pkl generated")
    except Exception as e:
        print(f"  Eval generation failed: {e}")
        print(f"  Run manually: python -m alignment.scripts.analysis_model.evaluate_session"
              f" --session {ckpt_manager.session_id}")

    return model


def save_dataset_metadata(data_dir: Path, split_info: Dict):
    """
    Save unified dataset.json with entire/train/val sample IDs.

    Structure:
    {
      "seed": 42,
      "data_percent": 0.8,
      "val_ratio": 0.2,
      "entire": {"11": ["0", "1", ...], ...},
      "train": {"11": ["0", "1", ...], ...},
      "val": {"11": ["50", "51", ...], ...},
      "counts": {
        "entire": {"11": 1284, ..., "total": 9017},
        "train": {"11": 821, ..., "total": 5797},
        "val": {"11": 257, ..., "total": 1805}
      }
    }
    """
    # Build counts from the by_class dicts
    entire_counts = {tc: len(ids) for tc, ids in split_info['entire_by_class'].items()}
    entire_counts['total'] = sum(entire_counts.values())

    train_counts = {tc: len(ids) for tc, ids in split_info['train_by_class'].items()}
    train_counts['total'] = sum(train_counts.values())

    val_counts = {tc: len(ids) for tc, ids in split_info['val_by_class'].items()}
    val_counts['total'] = sum(val_counts.values())

    output = {
        'seed': split_info['seed'],
        'data_percent': split_info['train_percent'],
        'val_ratio': split_info['val_ratio'],
        'entire': split_info['entire_by_class'],
        'train': split_info['train_by_class'],
        'val': split_info['val_by_class'],
        'counts': {
            'entire': entire_counts,
            'train': train_counts,
            'val': val_counts,
        }
    }

    output_path = data_dir / "dataset.json"
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)

    return output_path


def compute_transforms(
    model_name: str,
    hdf5_path: str,
    session_dir: Path,
    global_scale: float = DEFAULT_GLOBAL_SCALE,
    n_points: int = 2048,
    seed: int = 42,
) -> Path:
    """
    Compute transforms for classical alignment methods (ICP, ICPPCA).

    This creates a session with transforms.pkl for all samples in the dataset.
    Classical methods don't need training - they just compute alignment transforms.

    IMPORTANT: Transforms are computed against TEMPLATES (not per-sample targets)
    to match inference behavior. This ensures fair comparison with neural methods.

    Args:
        model_name: 'icp' or 'icppca'
        hdf5_path: Path to 3dteethseg_canonicalized_u1to7_dataset.hdf5
        session_dir: Session directory to save results
        global_scale: Scale factor for ICP parameters
        n_points: Points per sample for transform computation
        seed: Random seed

    Returns:
        Path to transforms.pkl
    """
    import h5py
    import pickle

    print(f"\nComputing {model_name.upper()} transforms...")
    print(f"  Dataset: {hdf5_path}")
    print(f"  Session: {session_dir}")

    # Load templates and build model with built-in templates
    # CRITICAL: Model aligns to templates (not per-sample targets) to match inference
    from alignment.utils.data import load_all_templates
    templates = load_all_templates(n_points=n_points)
    print(f"  Templates loaded: {sorted(templates.keys())}")

    # Create model with templates (self-sufficient, end-to-end)
    model = build_model(model_name, global_scale=global_scale, templates=templates)

    # Create data directory
    data_dir = session_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    transforms_path = data_dir / "transforms.pkl"

    # Get all sample IDs
    with h5py.File(hdf5_path, 'r') as f:
        sample_ids = sorted([k for k in f.keys() if k.isdigit()])

    print(f"  Samples: {len(sample_ids)}")

    # Load existing transforms if resuming
    transforms = {}
    if transforms_path.exists():
        try:
            with open(transforms_path, 'rb') as f:
                transforms = pickle.load(f)
            print(f"  Loaded {len(transforms)} existing transforms")
        except Exception as e:
            print(f"  Warning: Could not load existing transforms: {e}")

    # Compute missing transforms
    missing = [sid for sid in sample_ids if sid not in transforms]
    if not missing:
        print(f"  All transforms already computed!")
        return transforms_path

    print(f"  Computing {len(missing)} transforms...")

    from alignment.utils.registration import chamfer_distance

    total_cd_template = 0.0
    total_cd_target = 0.0
    with h5py.File(hdf5_path, 'r') as f:
        for i, sample_id in enumerate(tqdm(missing, desc=f"  {model_name.upper()}")):
            grp = f[sample_id]
            source_raw = grp['source_points'][:].astype(np.float32)
            target = grp['target_points'][:].astype(np.float32)  # Per-sample target
            tooth_class = grp.attrs['tooth_class']

            # Preprocess source (center, scale, flip)
            source_pp = PairedAlignmentDataset.preprocess_single(
                source_raw, tooth_class, global_scale
            )

            # Get pair class for ICP parameters and template lookup
            pair_class = fdi_to_pair_class(tooth_class)

            # Subsample for transform computation
            source_sub = subsample_points(source_pp, n_points, seed=42)

            # Compute transform against built-in TEMPLATE (model is self-sufficient)
            T = model.compute_transform(source_sub, pair_class=pair_class)
            transforms[sample_id] = T

            # Apply transform
            R, t = T[:3, :3], T[:3, 3]
            aligned = (source_sub @ R.T + t).astype(np.float32)

            # Compute CD against template
            template = templates[pair_class]
            template_sub = subsample_points(template, n_points, seed=42)
            cd_template = chamfer_distance(aligned, template_sub)
            total_cd_template += cd_template

            # Compute CD against per-sample target
            target_sub = subsample_points(target, n_points, seed=42)
            cd_target = chamfer_distance(aligned, target_sub)
            total_cd_target += cd_target

            # Save periodically
            if (i + 1) % 500 == 0:
                with open(transforms_path, 'wb') as out_f:
                    pickle.dump(transforms, out_f)

    # Final save
    with open(transforms_path, 'wb') as f:
        pickle.dump(transforms, f)

    # Compute statistics
    n_computed = len(missing)
    mean_cd_template = total_cd_template / n_computed if n_computed > 0 else 0.0
    mean_cd_target = total_cd_target / n_computed if n_computed > 0 else 0.0
    print(f"\n  Computed {n_computed} transforms (aligned to templates)")
    print(f"  Mean CD (to template): {mean_cd_template:.6f}")
    print(f"  Mean CD (to target):   {mean_cd_target:.6f}")

    # Get stratified split for summary
    train_ids, val_ids, split_info = create_stratified_split(hdf5_path, seed=seed)

    # Save summary with consistent keys (matching neural network sessions)
    summary = {
        'session_id': session_dir.name,
        'data_percent': 1.0,
        'train_samples': len(train_ids),
        'val_samples': len(val_ids),
        'batch_size': None,
        'steps_per_epoch': None,
        'total_steps': None,
        'total_epochs': None,
        'final_train_loss': None,
        'final_train_cd_target': mean_cd_target,
        'final_train_cd_template': mean_cd_template,
        'best_train_loss': None,
        'training_time_sec': None,
        'optimizer': None,
        'lr': None,
        'scheduler': None,
    }

    summary_path = session_dir / "summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    # Save dataset info
    save_dataset_metadata(data_dir, split_info)

    print(f"\n  Saved: {transforms_path}")
    print(f"  Saved: {summary_path}")

    return transforms_path


def load_checkpoint(checkpoint_path: str, model, optimizer, scheduler, device):
    """Load checkpoint and restore training state.

    Returns dict with: start_epoch, start_step, best_val_loss, session_id, config, data_percent
    """
    print(f"\nLoading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if scheduler and checkpoint.get('scheduler_state_dict'):
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    start_epoch = checkpoint.get('epoch', 0) + 1
    start_step = checkpoint.get('step', 0)  # For step-based checkpoints
    best_val_loss = checkpoint.get('val_loss', checkpoint.get('train_loss', float('inf')))
    session_id = checkpoint.get('session_id')
    config = checkpoint.get('config', {})
    data_percent = checkpoint.get('data_percent')

    # Determine if this is a step-based checkpoint
    is_step_mode = 'step' in checkpoint and start_step > 0

    if is_step_mode:
        print(f"  Session: {session_id}")
        print(f"  Resumed from step {start_step} (epoch {checkpoint.get('epoch', 0)})")
        print(f"  Previous train loss: {checkpoint.get('train_loss', 0):.6f}")
    else:
        print(f"  Session: {session_id}")
        print(f"  Resumed from epoch {checkpoint.get('epoch', 0)}")
        print(f"  Previous val loss: {best_val_loss:.6f}")

    return {
        'start_epoch': start_epoch,
        'start_step': start_step,
        'best_val_loss': best_val_loss,
        'session_id': session_id,
        'config': config,
        'data_percent': data_percent,
        'is_step_mode': is_step_mode,
    }


def train(config: dict, args: argparse.Namespace):
    """Main training function."""
    # Set random seed
    seed = config.get('seed', 42)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    # Setup device
    device = setup_device(config)

    # Setup checkpoint manager FIRST (we need session_dir for transform cache path)
    checkpoint_dir = config.get('checkpoint', {}).get('save_dir', 'instance/sessions')
    start_epoch = 1
    resume_info = None
    ckpt_manager = None

    if args.resume:
        # Resume from specific checkpoint file - need to extract session_id from path
        # We'll create ckpt_manager after loading checkpoint below
        pass
    elif args.continue_training:
        # Continue from latest session or specified session
        ckpt_path = CheckpointManager.find_latest_checkpoint(
            checkpoint_dir, args.session
        )
        if ckpt_path:
            # Extract session_id from path before loading model
            ckpt_manager = CheckpointManager(checkpoint_dir, session_id=ckpt_path.parent.parent.name)

            # Load step-mode settings from session config if not provided via CLI
            session_config_path = ckpt_manager.session_dir / "config.yaml"
            if session_config_path.exists():
                with open(session_config_path) as f:
                    session_config = yaml.safe_load(f)
                training_cfg = session_config.get('training', {})

                # Use session config values as defaults (CLI args override)
                if training_cfg.get('step_mode') and not args.step_mode:
                    args.step_mode = True
                if training_cfg.get('total_steps') and not args.total_steps:
                    args.total_steps = training_cfg['total_steps']
                if training_cfg.get('save_every_steps') and not args.save_every_steps:
                    args.save_every_steps = training_cfg['save_every_steps']
                if training_cfg.get('log_every_steps') and not args.log_every_steps:
                    args.log_every_steps = training_cfg['log_every_steps']

                print(f"Loaded step-mode settings from session config:")
                print(f"  step_mode: {args.step_mode}")
                print(f"  total_steps: {args.total_steps}")
                print(f"  save_every_steps: {args.save_every_steps}")
                print(f"  log_every_steps: {args.log_every_steps}")
        else:
            print("No previous session found. Starting fresh.")
            ckpt_manager = CheckpointManager(checkpoint_dir, session_suffix=args.session_name)
    else:
        # New training session
        ckpt_manager = CheckpointManager(checkpoint_dir, session_suffix=args.session_name)

    # Create dataloaders
    print("\nLoading data...")
    training_dataset_path = config['data']['training_dataset_path']
    data_percent = args.data_percent if args.data_percent is not None else 1.0

    # Get augmentation config
    aug_config = config.get('augmentation', {})
    rotation_range = aug_config.get('rotation_range', np.pi)  # Default: full SO(3)
    translation_range = aug_config.get('translation_range', 0.1)

    # Check if using ICP pre-alignment (for hybrid model training)
    use_icp_prealign = config['data'].get('use_icp_prealign', False)
    data_is_prealigned = config['data'].get('data_is_prealigned', False)

    # Set up transform cache path, prealign model, and templates
    transform_cache_path = None
    prealign_model = None
    templates = None
    if use_icp_prealign and ckpt_manager:
        transform_cache_path = ckpt_manager.data_dir / "transforms.pkl"
        # Create ICPPCA model for computing transforms
        from alignment.models.networks import ICPPCAAlignment
        prealign_model = ICPPCAAlignment(global_scale=config['data']['global_scale'])

        # Load templates for training/inference consistency
        # This ensures ICPPCA transforms are computed against templates (like inference)
        # rather than per-sample targets (which caused the training/inference mismatch)
        from alignment.utils.data import load_all_templates
        templates = load_all_templates(n_points=config['data']['n_points'])

        print(f"Using PCA+ICP pre-alignment (Hybrid training mode)")
        print(f"  Transform cache: {transform_cache_path}")
        print(f"  Templates loaded: {sorted(templates.keys())}")
    if data_is_prealigned:
        print("Using pre-aligned dataset (ICPPCA mode)")

    train_loader, val_loader, split_info = create_stratified_dataloaders(
        hdf5_path=training_dataset_path,
        train_percent=data_percent,
        batch_size=config['training']['batch_size'],
        n_points=config['data']['n_points'],
        global_scale=config['data']['global_scale'],
        val_ratio=1 - config['data']['train_ratio'],
        num_workers=config['device']['num_workers'],
        seed=seed,
        augment_rotation_range=rotation_range,
        augment_translation_range=translation_range,
        use_icp_prealign=use_icp_prealign,
        data_is_prealigned=data_is_prealigned,
        transform_cache_path=transform_cache_path,
        prealign_model=prealign_model,
        templates=templates,
    )
    print(f"Dataset: {training_dataset_path}")
    print(f"Data percent: {data_percent * 100:.0f}%")
    print(f"Training samples: {split_info['train_total']}")
    print(f"Validation samples: {split_info['val_total']}")

    # Create model
    print("\nCreating model...")
    model = create_model(config, device)

    # Inject templates for models that need them (e.g., PointNetLK)
    # Must happen BEFORE load_state_dict so registered buffers exist
    if hasattr(model, 'set_templates') and not getattr(model, '_templates_set', False):
        from alignment.utils.data import load_all_templates
        n_pts = config['data'].get('n_points', 2048)
        tpl = load_all_templates(n_points=n_pts)
        model.set_templates(tpl)
        model = model.to(device)  # Move new buffers to device
        print(f"  Injected {len(tpl)} templates into model")

    # Load Stage 1 checkpoint for 3-stage models
    if hasattr(model, 'load_stage1'):
        stage1_ckpt = config.get('model', {}).get('stage1_checkpoint')
        if stage1_ckpt:
            from pathlib import Path
            import shutil
            ckpt_path = Path(stage1_ckpt)
            if not ckpt_path.is_absolute():
                ckpt_path = Path(__file__).parent.parent.parent.parent / ckpt_path

            # Copy Stage 1 into session dir (self-contained)
            if hasattr(args, 'session') and args.session:
                session_dir = Path(args.session) if Path(args.session).is_absolute() else Path(__file__).parent.parent.parent.parent / 'instance' / 'sessions' / args.session
            else:
                session_dir = None
            if session_dir:
                stage1_dir = session_dir / 'stage1'
                stage1_local = stage1_dir / 'pointnet.pt'
                if stage1_local.exists():
                    # Use existing local copy (resume/inference)
                    ckpt_path = stage1_local
                elif ckpt_path.exists():
                    # Copy for new session + save metadata
                    stage1_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(str(ckpt_path), str(stage1_local))
                    import json
                    meta = {'source': str(ckpt_path), 'copied_at': str(Path(__file__).name)}
                    (stage1_dir / 'metadata.json').write_text(json.dumps(meta, indent=2))
                    ckpt_path = stage1_local
                    print(f"  Copied Stage 1 checkpoint to session: {stage1_local}")

            model.load_stage1(str(ckpt_path))

            # Transfer learning: init Stage 3 from PointNet (new sessions only)
            if hasattr(model, 'init_stage3_from_pointnet') and not getattr(args, 'resume', None):
                model.init_stage3_from_pointnet(str(ckpt_path))

            model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    # Epochs (optional - step_mode doesn't need it)
    epochs = args.epochs or config['training'].get('epochs', 100)

    # Create optimizer and scheduler
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config, epochs)

    # Create loss function
    criterion = create_loss_fn(config)

    # Handle resume/continue with model loading
    if args.resume:
        # Resume from specific checkpoint file
        resume_info = load_checkpoint(args.resume, model, optimizer, scheduler, device)
        ckpt_manager = CheckpointManager(checkpoint_dir, resume_info['session_id'])
        ckpt_manager.best_loss = resume_info['best_val_loss']
        start_epoch = resume_info['start_epoch']
    elif args.continue_training and ckpt_manager:
        ckpt_path = CheckpointManager.find_latest_checkpoint(
            checkpoint_dir, args.session
        )
        if ckpt_path:
            resume_info = load_checkpoint(str(ckpt_path), model, optimizer, scheduler, device)
            ckpt_manager.best_loss = resume_info['best_val_loss']
            start_epoch = resume_info['start_epoch']

            # Update scheduler min_lr from config (allows lowering floor on resume)
            sched_config = config['training'].get('scheduler', {})
            config_min_lr = sched_config.get('min_lr', 1e-5)
            if hasattr(scheduler, 'min_lr') and scheduler.min_lr != config_min_lr:
                print(f"  Updated scheduler min_lr: {scheduler.min_lr} -> {config_min_lr}")
                scheduler.min_lr = config_min_lr

    # Use config values as defaults for CLI args if not specified
    if args.total_steps is None:
        args.total_steps = config['training'].get('total_steps', 50000)
    if args.save_every_steps is None:
        args.save_every_steps = config['training'].get('save_every_steps', 2000)
    if args.log_every_steps is None:
        args.log_every_steps = config['training'].get('log_every_steps', 200)

    # Save config for this session (include step-mode settings)
    config['training']['step_mode'] = args.step_mode
    config['training']['total_steps'] = args.total_steps
    config['training']['save_every_steps'] = args.save_every_steps
    config['training']['log_every_steps'] = args.log_every_steps
    ckpt_manager.save_config(config)

    print(f"\nSession: {ckpt_manager.session_id}")
    print(f"Checkpoints: {ckpt_manager.session_dir}")

    # Step-mode training (for data scaling experiments)
    if args.step_mode:
        if split_info is None:
            # Create a minimal split_info for non-stratified case
            split_info = {
                'train_total': len(train_loader.dataset),
                'val_total': len(val_loader.dataset),
                'seed': seed,
                'train_percent': args.data_percent or 1.0,
                'per_class': {},
            }
        return train_step_mode(
            config, args, model, train_loader,
            optimizer, scheduler, criterion, device, ckpt_manager, split_info,
            resume_info=resume_info, val_loader=val_loader,
        )

    # Epoch-based training loop
    print(f"\nStarting training for {epochs} epochs (from epoch {start_epoch})...")
    print("=" * 60)

    for epoch in range(start_epoch, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")

        # Train
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, config
        )

        # Validate
        val_metrics = validate(model, val_loader, criterion, device, config)

        # Update scheduler
        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(val_metrics['total'])
        else:
            scheduler.step()

        # Get current learning rate
        current_lr = optimizer.param_groups[0]['lr']

        # Print metrics
        print(f"  Train Loss: {train_metrics['total']:.6f} (CD: {train_metrics['chamfer']:.6f})")
        print(f"  Val Loss:   {val_metrics['total']:.6f} (CD: {val_metrics['chamfer']:.6f})")
        print(f"  LR: {current_lr:.6f}")

        # Save checkpoint (every epoch)
        ckpt_path, is_best = ckpt_manager.save_checkpoint(
            model, optimizer, scheduler, epoch,
            train_metrics['total'], val_metrics['total'], config
        )

        if is_best:
            print(f"  ★ NEW BEST! Val Loss: {val_metrics['total']:.6f}")
        print(f"  Saved: {ckpt_path.name}")

    print("\n" + "=" * 60)
    print(f"Training complete!")
    print(f"\nSession: {ckpt_manager.session_id}")
    print(f"Best validation loss: {ckpt_manager.best_loss:.6f} (epoch {ckpt_manager.best_epoch})")
    print(f"\nEpoch Summary:")
    print(ckpt_manager.get_metrics_summary())

    return model


def list_sessions(args):
    """List all training sessions."""
    checkpoint_dir = "instance/sessions"
    sessions = CheckpointManager.list_sessions(checkpoint_dir)

    if not sessions:
        print("No training sessions found.")
        return

    print("\nTraining Sessions:")
    print("=" * 60)
    for s in sessions:
        best_str = f"Best: {s['best_loss']:.6f} @ epoch {s['best_epoch']}" if s['best_loss'] else "No best"
        print(f"  {s['session_id']}  |  {s['epochs']:3d} epochs  |  {best_str}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description='Train ToothGenNet Alignment')
    parser.add_argument('--config', type=str, default='models/training/configs/default.yaml',
                        help='Path to config file')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Override number of epochs')
    parser.add_argument('--lr', type=float, default=None,
                        help='Override learning rate')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Override batch size')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to specific checkpoint file to resume from')
    parser.add_argument('--continue-training', action='store_true',
                        help='Continue from latest session (or --session)')
    parser.add_argument('--session', type=str, default=None,
                        help='Specific session ID to continue from (e.g., 20251227_161934)')
    parser.add_argument('--session-name', type=str, default=None,
                        help='Custom session name suffix (e.g., "data_100_percent"). Will be appended to datetime with "__"')
    parser.add_argument('--list-sessions', action='store_true',
                        help='List all training sessions and exit')

    # Data scaling experiment arguments
    parser.add_argument('--data-percent', type=float, default=None,
                        help='Percentage of training data per class (0.1-1.0). Uses stratified sampling.')
    parser.add_argument('--total-steps', type=int, default=None,
                        help='Total training steps. Uses config value if not specified.')
    parser.add_argument('--save-every-steps', type=int, default=None,
                        help='Save checkpoint every N steps. Requires --step-mode.')
    parser.add_argument('--step-mode', action='store_true',
                        help='Use step-based checkpoints (step_XXXXXX.pt). Saves step 0 by default.')
    parser.add_argument('--log-every-steps', type=int, default=None,
                        help='Print progress every N steps. Uses config value if not specified.')

    args = parser.parse_args()

    # Handle list-sessions command
    if args.list_sessions:
        list_sessions(args)
        return

    # Load config
    config = load_config(args.config)

    # Override with command line arguments
    if args.lr:
        config['training']['lr'] = args.lr
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size

    print("ToothGenNet Alignment Training")
    print("=" * 60)
    print(f"Config: {args.config}")
    if args.step_mode or config['training'].get('step_mode'):
        print(f"Step mode: total_steps={config['training'].get('total_steps', args.total_steps)}")
    else:
        print(f"Epochs: {args.epochs or config['training'].get('epochs', 100)}")
    print(f"LR: {config['training']['lr']}")
    print(f"Batch size: {config['training']['batch_size']}")

    # Train
    train(config, args)


if __name__ == '__main__':
    main()
