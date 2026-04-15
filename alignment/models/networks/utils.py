"""
Shared utilities for rotation and transformation.

All rotation/transform functions are pure functions (no state) for easy testing.
"""

import torch
import torch.nn.functional as F


def rotation_6d_to_matrix(r6d: torch.Tensor) -> torch.Tensor:
    """
    Convert 6D rotation representation to rotation matrix via Gram-Schmidt.

    Reference: Zhou et al., "On the Continuity of Rotation Representations" (CVPR 2019)

    Args:
        r6d: (B, 6) first two columns of rotation matrix [a1, a2]

    Returns:
        (B, 3, 3) rotation matrices in SO(3)
    """
    a1, a2 = r6d[:, :3], r6d[:, 3:6]

    # Gram-Schmidt orthogonalization
    b1 = F.normalize(a1, dim=1)
    b2 = a2 - (b1 * a2).sum(dim=1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=1)
    b3 = torch.cross(b1, b2, dim=1)

    return torch.stack([b1, b2, b3], dim=2)


def quaternion_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """
    Convert quaternion to rotation matrix.

    Args:
        q: (B, 4) quaternions [w, x, y, z], assumed normalized

    Returns:
        (B, 3, 3) rotation matrices
    """
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    return torch.stack([
        1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*x*z + 2*w*y,
        2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x,
        2*x*z - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y,
    ], dim=1).view(-1, 3, 3)


def apply_rigid_transform(
    points: torch.Tensor,
    rotation_matrix: torch.Tensor,
    translation: torch.Tensor
) -> torch.Tensor:
    """
    Apply rigid transform to point cloud: P' = P @ R^T + t

    Args:
        points: (B, N, 3) input point cloud
        rotation_matrix: (B, 3, 3) rotation matrices
        translation: (B, 3) translation vectors

    Returns:
        (B, N, 3) transformed points
    """
    return torch.bmm(points, rotation_matrix.transpose(1, 2)) + translation.unsqueeze(1)


def build_transform_matrix(
    rotation_matrix: torch.Tensor,
    translation: torch.Tensor
) -> torch.Tensor:
    """
    Build 4x4 homogeneous transformation matrix from R and t.

    Args:
        rotation_matrix: (B, 3, 3) rotation matrices
        translation: (B, 3) translation vectors

    Returns:
        (B, 4, 4) transformation matrices
    """
    B = rotation_matrix.shape[0]
    device = rotation_matrix.device
    dtype = rotation_matrix.dtype

    transform = torch.eye(4, device=device, dtype=dtype).unsqueeze(0).expand(B, -1, -1).clone()
    transform[:, :3, :3] = rotation_matrix
    transform[:, :3, 3] = translation

    return transform


def apply_transform_4x4(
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
    B, N, _ = points.shape
    device = points.device
    dtype = points.dtype

    # Convert to homogeneous coordinates
    ones = torch.ones(B, N, 1, device=device, dtype=dtype)
    points_homo = torch.cat([points, ones], dim=2)  # (B, N, 4)

    # Apply transform: points @ T^T
    transformed = torch.bmm(points_homo, transform.transpose(1, 2))

    return transformed[:, :, :3]


def identity_rotation_6d() -> torch.Tensor:
    """Return 6D representation of identity rotation [1,0,0,0,1,0]."""
    return torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])


def identity_quaternion() -> torch.Tensor:
    """Return quaternion representation of identity rotation [1,0,0,0]."""
    return torch.tensor([1.0, 0.0, 0.0, 0.0])
