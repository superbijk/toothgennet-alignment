"""
AlignmentPointNet - PointNet-based tooth alignment model.

Official PointNet encoder + pose regression head for tooth alignment.
Reference: PointNet (Qi et al., CVPR 2017)
"""

import torch
import torch.nn as nn
from typing import Dict

from ..base import AlignmentModelBase
from .encoder import PointNetEncoder


class AlignmentPointNet(AlignmentModelBase):
    """
    PointNet encoder + pose regression for tooth alignment.

    Architecture (from official repo):
    - STN3d: Input spatial transformer (3x3)
    - Conv1d: 3 -> 64 -> 128 -> 1024
    - MaxPool -> 1024 global features
    - Class embedding (64 dim)
    - MLP head for pose regression (6D rotation + 3D translation)
    """

    model_name = "pointnet"

    def __init__(
        self,
        feature_dim: int = 1024,
        dropout: float = 0.3,
        use_6d_rotation: bool = True,
        num_classes: int = 7,
        class_embedding_dim: int = 64,
    ):
        super().__init__(use_6d_rotation=use_6d_rotation)

        # Official PointNet encoder (with STN)
        self.encoder = PointNetEncoder(
            global_feat=True,
            feature_transform=True,  # Use 64x64 feature transform
            channel=3
        )

        # Class embedding for tooth type conditioning
        self.class_embedding = nn.Embedding(num_classes, class_embedding_dim)

        # MLP head for pose regression
        # Official encoder outputs 1024 features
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

        # Official encoder expects (B, C, N)
        x = source.transpose(1, 2).contiguous()  # (B, 3, N)

        # Get global features (ignore STN transforms for now)
        features, trans, trans_feat = self.encoder(x)  # (B, 1024)

        # Class embedding
        class_emb = self.class_embedding(class_idx)  # (B, 64)
        combined = torch.cat([features, class_emb], dim=1)

        # Predict pose
        output = self.mlp(combined)

        # Split into rotation and translation
        rotation_raw = output[:, :self.rotation_dim]
        translation = output[:, self.rotation_dim:]

        # Build output using base class method
        return self.build_output(source, rotation_raw, translation)
