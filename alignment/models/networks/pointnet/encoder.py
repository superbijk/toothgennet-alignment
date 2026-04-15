"""
PointNet encoder wrapper.

Wraps the official PointNet encoder from yanx27/Pointnet_Pointnet2_pytorch.
"""

from ...sources.pointnet_pointnet2.models.pointnet_utils import PointNetEncoder as _OfficialEncoder


class PointNetEncoder(_OfficialEncoder):
    """
    Official PointNet encoder with Spatial Transformer Networks (STN).

    Architecture:
    - STN3d: Input spatial transformer (3x3)
    - Conv1d: 3 -> 64 -> 128 -> 1024
    - MaxPool -> 1024 global features
    - Optional: STNkd for 64-dim feature transform

    Args:
        global_feat: If True, return global feature (B, 1024).
                     If False, return per-point features (B, 1024, N).
        feature_transform: If True, apply 64x64 feature transformation.
        channel: Input channel dimension (default 3 for xyz).

    Returns:
        features: (B, 1024) global features
        trans: (B, 3, 3) input transformation
        trans_feat: (B, 64, 64) feature transformation (if feature_transform=True)
    """
    pass
