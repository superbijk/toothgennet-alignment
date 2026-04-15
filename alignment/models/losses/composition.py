"""
SE(3) composition loss for alignment training.

Loss = ||T_pred @ inv(T_gt) - I||_F^2

This directly supervises the transformation in SE(3) space.
Equivalent to combined rotation + translation MSE but formulated as
a single matrix operation.

Used by all neural alignment methods:
- PointNet: T_pred from model, T_gt from augmentation
- PointNetLK: T_pred = model.g, T_gt from augmentation
- PointNet-PCA-ICP: T_pred = T_nn @ T_pcaicp, T_gt from augmentation
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple

from .chamfer import chamfer_distance


def composition_loss(T_pred: torch.Tensor, T_gt: torch.Tensor) -> torch.Tensor:
    """
    Compute SE(3) composition loss: ||T_pred @ inv(T_gt) - I||_F^2

    Args:
        T_pred: (B, 4, 4) predicted transformation matrices
        T_gt: (B, 4, 4) ground truth transformation matrices

    Returns:
        Scalar loss (mean over batch)
    """
    B = T_pred.shape[0]
    device = T_pred.device

    T_gt_inv = torch.linalg.inv(T_gt)
    T_error = torch.bmm(T_pred, T_gt_inv)

    I = torch.eye(4, device=device).unsqueeze(0).expand(B, -1, -1)
    loss = torch.nn.functional.mse_loss(T_error, I)

    return loss


class CompositionLoss(nn.Module):
    """
    SE(3) composition loss with optional CD monitoring.

    Training loss: ||T_pred @ inv(T_gt) - I||_F^2
    Monitoring (no gradient): Chamfer Distance on aligned points
    """

    def __init__(self, monitor_cd: bool = True, **kwargs):
        super().__init__()
        self.monitor_cd = monitor_cd

    def forward(
        self,
        pred_points: torch.Tensor,
        target_points: torch.Tensor,
        T_pred: torch.Tensor = None,
        T_gt: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Composition loss: ||T_pred @ T_gt^{-1} - I||_F^2

        Args:
            pred_points: (B, N, 3) aligned points (for CD monitoring only)
            target_points: (B, M, 3) target points (for CD monitoring only)
            T_pred: (B, 4, 4) predicted transform — REQUIRED
            T_gt: (B, 4, 4) ground truth transform — REQUIRED

        Returns:
            loss: Scalar composition loss
            loss_dict: Dict with 'composition' and optionally 'chamfer'
        """
        if T_pred is None or T_gt is None:
            raise ValueError(
                "CompositionLoss requires T_pred and T_gt. "
                "All training modes must provide 4x4 transform matrices."
            )

        loss_dict = {}
        comp_loss = composition_loss(T_pred, T_gt)
        loss_dict['composition'] = comp_loss.item()

        # Monitor CD without gradient (not part of loss, for logging only)
        if self.monitor_cd:
            with torch.no_grad():
                cd = chamfer_distance(pred_points, target_points)
                loss_dict['chamfer'] = cd.item()

        loss_dict['total'] = comp_loss.item()
        return comp_loss, loss_dict


class PointNetLKOfficialLoss(nn.Module):
    """
    Official PointNetLK loss: feature residual + SE(3) composition.

    loss = ||r||^2 + ||g * igt^-1 - I||^2

    where r = f(transformed_source) - f(template) is the LK feature residual.
    Only applicable to PointNetLK (requires feature_residual in model output).
    """

    def __init__(self, monitor_cd: bool = True, **kwargs):
        super().__init__()
        self.monitor_cd = monitor_cd

    def forward(
        self,
        pred_points: torch.Tensor,
        target_points: torch.Tensor,
        T_pred: torch.Tensor = None,
        T_gt: torch.Tensor = None,
        feature_residual: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_dict = {}
        total_loss = torch.tensor(0.0, device=pred_points.device)

        # Term 1: Feature residual ||r||^2
        if feature_residual is not None:
            z = torch.zeros_like(feature_residual)
            loss_r = torch.nn.functional.mse_loss(feature_residual, z, reduction='sum')
            total_loss = total_loss + loss_r
            loss_dict['feat_residual'] = loss_r.item()

        # Term 2: SE(3) composition ||T_pred @ inv(T_gt) - I||^2
        if T_pred is not None and T_gt is not None:
            loss_g = composition_loss(T_pred, T_gt)
            total_loss = total_loss + loss_g
            loss_dict['composition'] = loss_g.item()

        # Monitor CD
        if self.monitor_cd:
            with torch.no_grad():
                cd = chamfer_distance(pred_points, target_points)
                loss_dict['chamfer'] = cd.item()

        loss_dict['total'] = total_loss.item()
        return total_loss, loss_dict
