"""
Variational PointNet encoder based on PointFlow.

Reference: https://github.com/stevenygd/PointFlow/blob/master/models/networks.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PointNetVAEEncoder(nn.Module):
    """
    VAE encoder for point clouds.

    Based on PointFlow's Encoder class with separate mean and log_var branches.
    Outputs mean and log_var for reparameterization trick.

    Architecture:
    - Conv1d backbone: 3 -> 128 -> 128 -> 256 -> 512
    - MaxPool for global features
    - Two parallel FC branches:
      - Mean branch: 512 -> 256 -> 128 -> zdim
      - LogVar branch: 512 -> 256 -> 128 -> zdim
    """

    def __init__(self, zdim: int = 512, input_dim: int = 3):
        super().__init__()
        self.zdim = zdim

        # Shared encoder backbone (Conv1d layers)
        self.conv1 = nn.Conv1d(input_dim, 128, 1)
        self.conv2 = nn.Conv1d(128, 128, 1)
        self.conv3 = nn.Conv1d(128, 256, 1)
        self.conv4 = nn.Conv1d(256, 512, 1)
        self.bn1 = nn.BatchNorm1d(128)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(256)
        self.bn4 = nn.BatchNorm1d(512)

        # Mean branch
        self.fc1_m = nn.Linear(512, 256)
        self.fc2_m = nn.Linear(256, 128)
        self.fc3_m = nn.Linear(128, zdim)
        self.fc_bn1_m = nn.BatchNorm1d(256)
        self.fc_bn2_m = nn.BatchNorm1d(128)

        # Log-variance branch
        self.fc1_v = nn.Linear(512, 256)
        self.fc2_v = nn.Linear(256, 128)
        self.fc3_v = nn.Linear(128, zdim)
        self.fc_bn1_v = nn.BatchNorm1d(256)
        self.fc_bn2_v = nn.BatchNorm1d(128)

    def forward(self, x: torch.Tensor):
        """
        Encode point cloud to latent distribution parameters.

        Args:
            x: (B, N, 3) input point cloud

        Returns:
            mean: (B, zdim) latent mean
            log_var: (B, zdim) latent log variance
        """
        # Transpose for Conv1d: (B, N, 3) -> (B, 3, N)
        x = x.transpose(1, 2)

        # Shared backbone
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.bn4(self.conv4(x))

        # Max pooling for global features
        x = torch.max(x, 2)[0]  # (B, 512)

        # Mean branch
        m = F.relu(self.fc_bn1_m(self.fc1_m(x)))
        m = F.relu(self.fc_bn2_m(self.fc2_m(m)))
        mean = self.fc3_m(m)

        # Log-variance branch
        v = F.relu(self.fc_bn1_v(self.fc1_v(x)))
        v = F.relu(self.fc_bn2_v(self.fc2_v(v)))
        log_var = self.fc3_v(v)

        return mean, log_var

    @staticmethod
    def reparameterize(mean: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick: z = mean + std * eps

        This allows gradients to flow through the sampling operation.

        Args:
            mean: (B, zdim) latent mean
            log_var: (B, zdim) latent log variance

        Returns:
            z: (B, zdim) sampled latent vector
        """
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mean + std * eps

    @staticmethod
    def kl_divergence(mean: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """
        Compute KL divergence from N(mean, var) to N(0, I).

        KL(q||p) = -0.5 * sum(1 + log(var) - mean^2 - var)

        Args:
            mean: (B, zdim) latent mean
            log_var: (B, zdim) latent log variance

        Returns:
            kl: (B,) KL divergence per sample
        """
        return -0.5 * torch.sum(1 + log_var - mean.pow(2) - log_var.exp(), dim=1)
