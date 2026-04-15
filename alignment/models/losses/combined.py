"""
Loss function for alignment training.

Supports two modes:
1. R/t supervision only (rotation_weight + translation_weight)
2. Chamfer Distance only (when R/t weights are 0)
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple

from .chamfer import chamfer_distance


class AlignmentLoss(nn.Module):
    """
    Loss function for tooth alignment training.

    When rotation_weight and translation_weight > 0:
        Uses direct R/t supervision (no CD)

    When rotation_weight and translation_weight = 0:
        Uses Chamfer Distance only
    """

    def __init__(
        self,
        rotation_weight: float = 1.0,
        translation_weight: float = 1.0,
        use_cd: bool = False,
        **kwargs
    ):
        """
        Args:
            rotation_weight: Weight for rotation matrix MSE loss
            translation_weight: Weight for translation vector MSE loss
            use_cd: If True, also compute CD (for logging/monitoring)
        """
        super().__init__()
        self.rotation_weight = rotation_weight
        self.translation_weight = translation_weight
        self.use_cd = use_cd
        self.mse = nn.MSELoss()

    def forward(
        self,
        pred_points: torch.Tensor,
        target_points: torch.Tensor,
        pred_R: torch.Tensor = None,
        target_R: torch.Tensor = None,
        pred_t: torch.Tensor = None,
        target_t: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute alignment loss.

        Args:
            pred_points: (B, N, 3) transformed source points
            target_points: (B, M, 3) target points
            pred_R: (B, 3, 3) predicted rotation matrix
            target_R: (B, 3, 3) ground truth rotation matrix
            pred_t: (B, 3) predicted translation vector
            target_t: (B, 3) ground truth translation vector

        Returns:
            loss: Scalar loss for backpropagation
            loss_dict: Dictionary with loss components (for logging)
        """
        loss_dict = {}
        total_loss = torch.tensor(0.0, device=pred_points.device)

        # R/t supervision mode
        use_rt_supervision = (self.rotation_weight > 0 or self.translation_weight > 0)

        if use_rt_supervision:
            # Rotation Loss (Frobenius norm of matrix difference)
            if self.rotation_weight > 0 and pred_R is not None and target_R is not None:
                target_R = target_R.to(pred_R.device)
                rot_loss = self.mse(pred_R, target_R)
                total_loss = total_loss + self.rotation_weight * rot_loss
                loss_dict['rot'] = rot_loss.item()

            # Translation Loss (MSE)
            if self.translation_weight > 0 and pred_t is not None and target_t is not None:
                target_t = target_t.to(pred_t.device)
                trans_loss = self.mse(pred_t, target_t)
                total_loss = total_loss + self.translation_weight * trans_loss
                loss_dict['trans'] = trans_loss.item()

            # Optionally compute CD for monitoring (not in loss)
            if self.use_cd:
                with torch.no_grad():
                    cd = chamfer_distance(pred_points, target_points)
                    loss_dict['chamfer'] = cd.item()
        else:
            # CD-only mode (fallback)
            cd_loss = chamfer_distance(pred_points, target_points)
            total_loss = cd_loss
            loss_dict['chamfer'] = cd_loss.item()

        loss_dict['total'] = total_loss.item()

        return total_loss, loss_dict
