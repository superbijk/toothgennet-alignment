"""
PointNetICPPCA - Hybrid ICPPCA pre-alignment + PointNet residual correction.

This model combines classical (PCA+ICP) and neural (PointNet) approaches:
1. ICPPCA provides coarse alignment
2. PointNet learns residual corrections

Training:
- Transforms are computed once per sample and cached
- PointNet is trained on pre-aligned data
- Loss is Chamfer Distance only (no rotation/translation supervision)

Inference:
1. Preprocess source (center, scale, flip)
2. Apply cached or computed ICPPCA transform
3. PointNet predicts residual correction

Usage:
    from alignment.models.networks import build_model

    # With built-in templates (self-sufficient, end-to-end)
    model = build_model('pointnet_icppca', templates={'U1': pts_u1, ...})
    T = model.compute_transform(source, pair_class='U1')  # Uses built-in template

    # Or with explicit target (backward compatible)
    model = build_model('pointnet_icppca')
    T = model.compute_transform(source, target, pair_class='U1')

    # For inference (after ICPPCA pre-alignment)
    result = model(source_prealigned, class_idx)
"""

from typing import Dict, Optional
import numpy as np
import torch
import torch.nn as nn

from alignment.models.config import DEFAULT_GLOBAL_SCALE
from .icppca import ICPPCAAlignment
from .pointnet import AlignmentPointNet
from .base import AlignmentModelBase


class PointNetICPPCA(AlignmentModelBase):
    """
    PointNet with ICPPCA pre-alignment.

    Hybrid model that uses classical ICPPCA for coarse alignment,
    then PointNet for residual correction.

    This is a neural network model (for training purposes) that
    delegates pre-alignment transform computation to ICPPCA.

    Args:
        feature_dim: PointNet feature dimension
        dropout: Dropout rate
        use_6d_rotation: Use 6D rotation representation
        num_classes: Number of tooth classes
        class_embedding_dim: Class embedding dimension
        global_scale: Scale factor for ICP parameters
        templates: Dict mapping pair_class (e.g., 'U1') to template points (N, 3).
            If provided, model becomes self-sufficient and can align without
            explicit target. Use load_all_templates() to get these.
    """

    model_name = "pointnet_icppca"
    is_classical = False  # Neural network, trainable

    def __init__(
        self,
        feature_dim: int = 1024,
        dropout: float = 0.3,
        use_6d_rotation: bool = True,
        num_classes: int = 7,
        class_embedding_dim: int = 64,
        global_scale: float = DEFAULT_GLOBAL_SCALE,
        templates: Dict[str, np.ndarray] = None,
    ):
        super().__init__(use_6d_rotation=use_6d_rotation)

        # ICPPCA for pre-alignment (classical, not trained)
        # Pass templates so ICPPCA is also self-sufficient
        self.icppca = ICPPCAAlignment(global_scale=global_scale, templates=templates)
        self.templates = templates or {}  # Store for direct access

        # PointNet for residual correction (trained)
        self.pointnet = AlignmentPointNet(
            feature_dim=feature_dim,
            dropout=dropout,
            use_6d_rotation=use_6d_rotation,
            num_classes=num_classes,
            class_embedding_dim=class_embedding_dim,
        )

        self.global_scale = global_scale

    def compute_transform(
        self,
        source: np.ndarray,
        target: np.ndarray = None,
        pair_class: str = 'U1',
    ) -> np.ndarray:
        """
        Compute ICPPCA transformation matrix (for caching).

        This is called during dataset preparation to compute
        pre-alignment transforms that are cached to disk.

        Args:
            source: (N, 3) source point cloud (preprocessed)
            target: (M, 3) target point cloud. If None, uses built-in template.
            pair_class: Tooth pair class (U1-U7) for ICP parameters and template lookup

        Returns:
            (4, 4) rigid transformation matrix
        """
        # Delegate to ICPPCA (which handles template lookup if target is None)
        return self.icppca.compute_transform(source, target, pair_class)

    def forward(
        self,
        source: torch.Tensor,
        class_idx: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for residual alignment correction.

        IMPORTANT: Input should be ALREADY pre-aligned using ICPPCA.
        This model learns to correct residual alignment errors.

        Args:
            source: (B, N, 3) pre-aligned point cloud
            class_idx: (B,) tooth class indices (0-6 for U1-U7)

        Returns:
            Dict with keys:
            - aligned: (B, N, 3) transformed points
            - rotation: (B, 6) 6D rotation representation
            - translation: (B, 3) translation vector
            - transform: (B, 4, 4) full transformation matrix
            - rotation_matrix: (B, 3, 3) rotation matrix
        """
        return self.pointnet(source, class_idx)

    @staticmethod
    def apply_transform_numpy(points: np.ndarray, T: np.ndarray) -> np.ndarray:
        """
        Apply 4x4 transformation to points (numpy).

        Args:
            points: (N, 3) point cloud
            T: (4, 4) transformation matrix

        Returns:
            (N, 3) transformed points
        """
        R = T[:3, :3]
        t = T[:3, 3]
        return (points @ R.T + t).astype(np.float32)
