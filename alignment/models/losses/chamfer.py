"""
Chamfer Distance loss for point cloud alignment.

Uses pytorch_pcd_metrics for consistent implementation with Teeth_CVAE.
Falls back to pure PyTorch implementation if StructuralLosses not available.
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
from typing import Tuple

# Try to import StructuralLosses, fallback to pure PyTorch implementation
try:
    # Add pytorch_pcd_metrics to path
    PYTORCH_PCD_METRICS_PATH = Path("/mnt/c/Users/chawa/OneDrive/CMU_PYTHON/pytorch_pcd_metrics/pytorch_structural_losses")
    sys.path.insert(0, str(PYTORCH_PCD_METRICS_PATH))
    from StructuralLosses.evaluation_metrics import distChamfer
    _STRUCTURAL_LOSSES_AVAILABLE = True
except ImportError:
    _STRUCTURAL_LOSSES_AVAILABLE = False


def _chamfer_distance_pytorch(source: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pure PyTorch implementation of Chamfer Distance.
    
    Args:
        source: (B, N, 3) source point cloud
        target: (B, M, 3) target point cloud
        
    Returns:
        dl: (B, N) min squared distance from source to target
        dr: (B, M) min squared distance from target to source
    """
    # Compute pairwise distances: (B, N, M)
    # dist[b, i, j] = ||source[b, i] - target[b, j]||^2
    source_expanded = source.unsqueeze(2)  # (B, N, 1, 3)
    target_expanded = target.unsqueeze(1)  # (B, 1, M, 3)
    diff = source_expanded - target_expanded  # (B, N, M, 3)
    dist = torch.sum(diff ** 2, dim=-1)  # (B, N, M)
    
    # Min distance from source to target: (B, N)
    dl = torch.min(dist, dim=2)[0]
    
    # Min distance from target to source: (B, M)
    dr = torch.min(dist, dim=1)[0]
    
    return dl, dr


def chamfer_distance(
    source: torch.Tensor,
    target: torch.Tensor,
    return_details: bool = False
) -> torch.Tensor:
    """
    Compute Chamfer Distance between two point clouds.

    CD = mean(min_dist(source -> target)) + mean(min_dist(target -> source))

    Args:
        source: (B, N, 3) source point cloud
        target: (B, M, 3) target point cloud
        return_details: If True, return individual direction losses

    Returns:
        loss: Scalar Chamfer distance (mean of squared distances)
        If return_details=True: (loss, loss_s2t, loss_t2s)
    """
    if _STRUCTURAL_LOSSES_AVAILABLE:
        dl, dr = distChamfer(source, target)
    else:
        dl, dr = _chamfer_distance_pytorch(source, target)

    # Per-batch CD: mean over points, then mean over batch
    loss_s2t = dl.mean(dim=1)  # (B,)
    loss_t2s = dr.mean(dim=1)  # (B,)
    per_batch_cd = loss_s2t + loss_t2s  # (B,)

    loss = per_batch_cd.mean()  # Scalar

    if return_details:
        return loss, loss_s2t.mean(), loss_t2s.mean()
    return loss


def chamfer_distance_sqrt(
    source: torch.Tensor,
    target: torch.Tensor,
    return_details: bool = False
) -> torch.Tensor:
    """
    Compute Chamfer Distance with square root (actual distances, not squared).

    Args:
        source: (B, N, 3) source point cloud
        target: (B, M, 3) target point cloud
        return_details: If True, return individual direction losses

    Returns:
        loss: Scalar Chamfer distance (actual distances)
    """
    if _STRUCTURAL_LOSSES_AVAILABLE:
        dl, dr = distChamfer(source, target)
    else:
        dl, dr = _chamfer_distance_pytorch(source, target)

    # Take square root for actual distances
    dl = torch.sqrt(torch.clamp(dl, min=1e-10))
    dr = torch.sqrt(torch.clamp(dr, min=1e-10))

    # Per-batch CD: mean over points, then mean over batch
    loss_s2t = dl.mean(dim=1)  # (B,)
    loss_t2s = dr.mean(dim=1)  # (B,)
    per_batch_cd = loss_s2t + loss_t2s  # (B,)

    loss = per_batch_cd.mean()  # Scalar

    if return_details:
        return loss, loss_s2t.mean(), loss_t2s.mean()
    return loss


def chamfer_distance_batch(
    source: torch.Tensor,
    target: torch.Tensor
) -> torch.Tensor:
    """
    Compute per-sample Chamfer distances for a batch.

    Args:
        source: (B, N, 3) source point cloud
        target: (B, M, 3) target point cloud

    Returns:
        losses: (B,) per-sample Chamfer distances
    """
    if _STRUCTURAL_LOSSES_AVAILABLE:
        dl, dr = distChamfer(source, target)
    else:
        dl, dr = _chamfer_distance_pytorch(source, target)

    # Per-batch CD: mean over points
    loss_s2t = dl.mean(dim=1)  # (B,)
    loss_t2s = dr.mean(dim=1)  # (B,)

    return loss_s2t + loss_t2s


class ChamferLoss(nn.Module):
    """
    Chamfer Distance loss module.
    """

    def __init__(self, use_sqrt: bool = False):
        super().__init__()
        self.use_sqrt = use_sqrt

    def forward(
        self,
        source: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        if self.use_sqrt:
            return chamfer_distance_sqrt(source, target)
        return chamfer_distance(source, target)
