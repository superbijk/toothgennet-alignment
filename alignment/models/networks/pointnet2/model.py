"""
AlignmentPointNet2 - PointNet++-based tooth alignment model.

Official PointNet++ encoder (SSG) + pose regression head for tooth alignment.
Reference: PointNet++ (Qi et al., NeurIPS 2017)
"""

import torch
import torch.nn as nn
from typing import Dict

from ..base import AlignmentModelBase
from .encoder import PointNetSetAbstraction


class AlignmentPointNet2(AlignmentModelBase):
    """
    PointNet++ encoder (SSG) + pose regression for tooth alignment.

    Architecture (Single-Scale Grouping from official repo):
    - SA1: 2048 -> 512 points, radius=0.2, 32 neighbors, [64,64,128]
    - SA2: 512 -> 128 points, radius=0.4, 64 neighbors, [128,128,256]
    - SA3: 128 -> 1 point (global), [256,512,1024]
    - Class embedding (64 dim)
    - MLP head for pose regression (6D rotation + 3D translation)
    """

    model_name = "pointnet2"

    def __init__(
        self,
        feature_dim: int = 1024,
        dropout: float = 0.3,
        use_6d_rotation: bool = True,
        num_classes: int = 7,
        class_embedding_dim: int = 64,
    ):
        super().__init__(use_6d_rotation=use_6d_rotation)

        # Official PointNet++ Set Abstraction layers (SSG)
        # Same architecture as pointnet2_cls_ssg.py
        self.sa1 = PointNetSetAbstraction(
            npoint=512, radius=0.2, nsample=32,
            in_channel=3, mlp=[64, 64, 128], group_all=False
        )
        self.sa2 = PointNetSetAbstraction(
            npoint=128, radius=0.4, nsample=64,
            in_channel=128 + 3, mlp=[128, 128, 256], group_all=False
        )
        self.sa3 = PointNetSetAbstraction(
            npoint=None, radius=None, nsample=None,
            in_channel=256 + 3, mlp=[256, 512, 1024], group_all=True
        )

        # Class embedding for tooth type conditioning
        self.class_embedding = nn.Embedding(num_classes, class_embedding_dim)

        # MLP head for pose regression
        mlp_input = 1024 + class_embedding_dim
        self.mlp = nn.Sequential(
            nn.Linear(mlp_input, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(256, self.rotation_dim + 3),
        )

        self._init_output()

    def _init_output(self):
        """Initialize output layer for identity transformation."""
        last_layer = self.mlp[-1]
        nn.init.zeros_(last_layer.weight)
        nn.init.zeros_(last_layer.bias)

        if self.use_6d_rotation:
            # 6D: first two columns of identity [1,0,0, 0,1,0]
            last_layer.bias.data[:6] = torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float32)

    def forward(self, source: torch.Tensor, class_idx: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass for tooth alignment.

        Args:
            source: (B, N, 3) input point cloud
            class_idx: (B,) tooth class indices (0-6 for U1-U7)

        Returns:
            Dict with keys:
            - aligned: (B, N, 3) transformed points
            - rotation: (B, 6) 6D rotation representation
            - translation: (B, 3) translation vector
            - transform: (B, 4, 4) full transformation matrix
            - rotation_matrix: (B, 3, 3) rotation matrix
        """
        B, N, _ = source.shape

        # Official SA layers expect (B, C, N)
        xyz = source.transpose(1, 2).contiguous()  # (B, 3, N)

        # Hierarchical set abstraction
        l1_xyz, l1_points = self.sa1(xyz, None)      # (B, 3, 512), (B, 128, 512)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)  # (B, 3, 128), (B, 256, 128)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)  # (B, 3, 1), (B, 1024, 1)

        # Global features
        features = l3_points.view(B, 1024)  # (B, 1024)

        # Class embedding
        class_emb = self.class_embedding(class_idx)
        combined = torch.cat([features, class_emb], dim=1)

        # Predict pose
        output = self.mlp(combined)

        # Split into rotation and translation
        rotation_raw = output[:, :self.rotation_dim]
        translation = output[:, self.rotation_dim:]

        # Build output using base class method
        return self.build_output(source, rotation_raw, translation)
