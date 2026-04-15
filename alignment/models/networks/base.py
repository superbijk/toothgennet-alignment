"""
Abstract base class for all alignment models.

All models must inherit from AlignmentModelBase and implement the forward() method.
"""

from abc import ABC, abstractmethod
from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import (
    rotation_6d_to_matrix,
    quaternion_to_matrix,
    apply_rigid_transform,
    build_transform_matrix,
    apply_transform_4x4,
)


class AlignmentModelBase(ABC, nn.Module):
    """
    Abstract base class for tooth alignment models.

    All models must implement:
    - forward(source, class_idx) -> Dict with required keys

    Provides shared utilities:
    - rotation_to_matrix() - Convert rotation representation to 3x3 matrix
    - build_output() - Build standard output dict from pose predictions
    - apply_transform() - Apply 4x4 transform to points

    Required output keys:
    - 'aligned': (B, N, 3) transformed points
    - 'rotation': (B, 6 or 4) rotation representation
    - 'translation': (B, 3) translation vector
    - 'transform': (B, 4, 4) full transformation matrix
    - 'rotation_matrix': (B, 3, 3) rotation matrix

    Optional output keys (for probabilistic models):
    - 'rotation_mean', 'rotation_logvar', 'rotation_std'
    - 'translation_mean', 'translation_logvar', 'translation_std'
    - 'z_mean', 'z_logvar' (latent space for KL loss)
    """

    # Neural models are not classical (trainable)
    is_classical = False

    def __init__(self, use_6d_rotation: bool = True):
        super().__init__()
        self._use_6d_rotation = use_6d_rotation

    @property
    def use_6d_rotation(self) -> bool:
        """Whether model uses 6D rotation (True) or quaternion (False)."""
        return self._use_6d_rotation

    @property
    def rotation_dim(self) -> int:
        """Output dimension for rotation: 6 for 6D, 4 for quaternion."""
        return 6 if self._use_6d_rotation else 4

    @abstractmethod
    def forward(
        self,
        source: torch.Tensor,
        class_idx: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass to predict alignment transformation.

        Args:
            source: (B, N, 3) input point cloud
            class_idx: (B,) tooth class indices (0-6 for U1-U7)

        Returns:
            Dict with required keys:
            - 'aligned': (B, N, 3) transformed points
            - 'rotation': (B, 6 or 4) rotation representation
            - 'translation': (B, 3) translation vector
            - 'transform': (B, 4, 4) full transformation matrix
            - 'rotation_matrix': (B, 3, 3) rotation matrix
        """
        pass

    def rotation_to_matrix(self, rotation: torch.Tensor) -> torch.Tensor:
        """
        Convert rotation representation to 3x3 rotation matrix.

        Args:
            rotation: (B, 6) for 6D or (B, 4) for quaternion

        Returns:
            (B, 3, 3) rotation matrices
        """
        if self._use_6d_rotation:
            return rotation_6d_to_matrix(rotation)
        else:
            return quaternion_to_matrix(F.normalize(rotation, dim=1))

    def build_output(
        self,
        source: torch.Tensor,
        rotation_raw: torch.Tensor,
        translation: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Build standard output dictionary from pose predictions.

        Args:
            source: (B, N, 3) input point cloud
            rotation_raw: (B, 6 or 4) raw rotation output
            translation: (B, 3) translation vector

        Returns:
            Dict with aligned, rotation, translation, transform, rotation_matrix
        """
        # Get normalized rotation representation
        if self._use_6d_rotation:
            rotation = rotation_raw
            rotation_matrix = rotation_6d_to_matrix(rotation)
        else:
            rotation = F.normalize(rotation_raw, dim=1)
            rotation_matrix = quaternion_to_matrix(rotation)

        # Apply transformation
        aligned = apply_rigid_transform(source, rotation_matrix, translation)
        transform = build_transform_matrix(rotation_matrix, translation)

        return {
            'aligned': aligned,
            'rotation': rotation,
            'translation': translation,
            'transform': transform,
            'rotation_matrix': rotation_matrix,
        }

    def apply_transform(
        self,
        points: torch.Tensor,
        transform: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply 4x4 transformation matrix to points.

        Args:
            points: (B, N, 3) point cloud
            transform: (B, 4, 4) transformation matrix

        Returns:
            (B, N, 3) transformed points
        """
        return apply_transform_4x4(points, transform)
