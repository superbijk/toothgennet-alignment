"""
AlignmentPointNetVAE - Probabilistic tooth alignment model.

Probabilistic alignment with uncertainty estimation for rotation and translation.
Based on PointFlow's VAE architecture.
"""

import torch
import torch.nn as nn
from typing import Dict

from ..base import AlignmentModelBase
from ..utils import rotation_6d_to_matrix, apply_rigid_transform, build_transform_matrix
from .encoder import PointNetVAEEncoder


class AlignmentPointNetVAE(AlignmentModelBase):
    """
    Probabilistic alignment with mean + std for rotation and translation.

    Architecture:
    - VAE encoder: PointCloud -> (z_mean, z_logvar)
    - Reparameterization: z ~ N(z_mean, exp(z_logvar))
    - Class embedding for tooth type conditioning
    - Separate mean/logvar heads for rotation and translation

    During training: sample from distributions
    During inference: use mean (deterministic)

    Output includes:
    - Standard alignment outputs (aligned, rotation, translation, etc.)
    - Uncertainty estimates (rotation_std, translation_std)
    - Latent variables for KL loss (z_mean, z_logvar)
    """

    model_name = "pointnetvae"

    def __init__(
        self,
        feature_dim: int = 512,
        dropout: float = 0.3,
        use_6d_rotation: bool = True,
        num_classes: int = 7,
        class_embedding_dim: int = 64,
    ):
        super().__init__(use_6d_rotation=use_6d_rotation)

        # VAE encoder
        self.encoder = PointNetVAEEncoder(zdim=feature_dim, input_dim=3)

        # Class embedding for tooth type conditioning
        self.class_embedding = nn.Embedding(num_classes, class_embedding_dim)

        # Combined input dimension
        mlp_input = feature_dim + class_embedding_dim

        # Rotation mean head
        self.rotation_mean_head = nn.Sequential(
            nn.Linear(mlp_input, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, self.rotation_dim),
        )

        # Rotation log-variance head
        self.rotation_logvar_head = nn.Sequential(
            nn.Linear(mlp_input, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, self.rotation_dim),
        )

        # Translation mean head
        self.translation_mean_head = nn.Sequential(
            nn.Linear(mlp_input, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 3),
        )

        # Translation log-variance head
        self.translation_logvar_head = nn.Sequential(
            nn.Linear(mlp_input, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 3),
        )

        self._init_output()

    def _init_output(self):
        """Initialize output layers for identity transform with low variance."""
        # Rotation mean: identity [1,0,0,0,1,0]
        nn.init.zeros_(self.rotation_mean_head[-1].weight)
        if self.use_6d_rotation:
            self.rotation_mean_head[-1].bias.data[:6] = torch.tensor(
                [1, 0, 0, 0, 1, 0], dtype=torch.float32
            )

        # Rotation log_var: small variance (log(0.01) ≈ -4.6)
        nn.init.zeros_(self.rotation_logvar_head[-1].weight)
        nn.init.constant_(self.rotation_logvar_head[-1].bias, -4.6)

        # Translation mean: zero
        nn.init.zeros_(self.translation_mean_head[-1].weight)
        nn.init.zeros_(self.translation_mean_head[-1].bias)

        # Translation log_var: small variance
        nn.init.zeros_(self.translation_logvar_head[-1].weight)
        nn.init.constant_(self.translation_logvar_head[-1].bias, -4.6)

    def forward(self, source: torch.Tensor, class_idx: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass for probabilistic tooth alignment.

        Args:
            source: (B, N, 3) input point cloud
            class_idx: (B,) tooth class indices (0-6 for U1-U7)

        Returns:
            Dict with keys:
            - aligned: (B, N, 3) transformed points
            - rotation: (B, 6) 6D rotation (sampled or mean)
            - translation: (B, 3) translation (sampled or mean)
            - transform: (B, 4, 4) full transformation matrix
            - rotation_matrix: (B, 3, 3) rotation matrix
            - rotation_mean: (B, 6) rotation mean
            - rotation_logvar: (B, 6) rotation log variance
            - rotation_std: (B, 6) rotation standard deviation
            - translation_mean: (B, 3) translation mean
            - translation_logvar: (B, 3) translation log variance
            - translation_std: (B, 3) translation standard deviation
            - z_mean: (B, feature_dim) encoder latent mean
            - z_logvar: (B, feature_dim) encoder latent log variance
        """
        B, N, _ = source.shape

        # Encode to latent distribution
        z_mean, z_logvar = self.encoder(source)

        # During training: sample; during eval: use mean
        if self.training:
            z = self.encoder.reparameterize(z_mean, z_logvar)
        else:
            z = z_mean

        # Class embedding
        class_emb = self.class_embedding(class_idx)
        combined = torch.cat([z, class_emb], dim=1)

        # Predict rotation distribution
        rotation_mean = self.rotation_mean_head(combined)
        rotation_logvar = self.rotation_logvar_head(combined)

        # Predict translation distribution
        translation_mean = self.translation_mean_head(combined)
        translation_logvar = self.translation_logvar_head(combined)

        # Sample during training, use mean during eval
        if self.training:
            rotation = self._reparameterize(rotation_mean, rotation_logvar)
            translation = self._reparameterize(translation_mean, translation_logvar)
        else:
            rotation = rotation_mean
            translation = translation_mean

        # Convert rotation to matrix
        rotation_matrix = rotation_6d_to_matrix(rotation)

        # Apply transform
        aligned = apply_rigid_transform(source, rotation_matrix, translation)
        transform = build_transform_matrix(rotation_matrix, translation)

        return {
            # Standard outputs
            'aligned': aligned,
            'rotation': rotation,
            'translation': translation,
            'transform': transform,
            'rotation_matrix': rotation_matrix,
            # Rotation distribution
            'rotation_mean': rotation_mean,
            'rotation_logvar': rotation_logvar,
            'rotation_std': torch.exp(0.5 * rotation_logvar),
            # Translation distribution
            'translation_mean': translation_mean,
            'translation_logvar': translation_logvar,
            'translation_std': torch.exp(0.5 * translation_logvar),
            # Encoder latent (for KL loss)
            'z_mean': z_mean,
            'z_logvar': z_logvar,
        }

    def _reparameterize(self, mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick for sampling."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + std * eps

    def kl_loss(self, output: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Compute total KL divergence loss for VAE regularization.

        Args:
            output: Forward pass output dict

        Returns:
            Total KL loss (mean over batch)
        """
        # Encoder latent KL
        z_kl = self.encoder.kl_divergence(output['z_mean'], output['z_logvar'])

        # Rotation distribution KL
        r_kl = -0.5 * torch.sum(
            1 + output['rotation_logvar'] - output['rotation_mean'].pow(2) - output['rotation_logvar'].exp(),
            dim=1
        )

        # Translation distribution KL
        t_kl = -0.5 * torch.sum(
            1 + output['translation_logvar'] - output['translation_mean'].pow(2) - output['translation_logvar'].exp(),
            dim=1
        )

        return (z_kl + r_kl + t_kl).mean()
