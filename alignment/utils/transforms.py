"""
Transformation utilities for working with rotation and translation.

Supports conversions between quaternions, rotation matrices,
Euler angles, and 4x4 transformation matrices.
"""

import numpy as np
import torch
from typing import Union


def quaternion_to_rotation_matrix(q: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
    """
    Convert quaternion to 3x3 rotation matrix.

    Args:
        q: (..., 4) quaternion [w, x, y, z]

    Returns:
        R: (..., 3, 3) rotation matrix
    """
    is_torch = isinstance(q, torch.Tensor)

    if is_torch:
        w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

        R = torch.stack([
            1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*x*z + 2*w*y,
            2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x,
            2*x*z - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y
        ], dim=-1).reshape(*q.shape[:-1], 3, 3)
    else:
        w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

        R = np.stack([
            1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*x*z + 2*w*y,
            2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x,
            2*x*z - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y
        ], axis=-1).reshape(*q.shape[:-1], 3, 3)

    return R


def rotation_matrix_to_quaternion(R: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
    """
    Convert 3x3 rotation matrix to quaternion.

    Uses Shepperd's method for numerical stability.

    Args:
        R: (..., 3, 3) rotation matrix

    Returns:
        q: (..., 4) quaternion [w, x, y, z]
    """
    is_torch = isinstance(R, torch.Tensor)

    if is_torch:
        batch_shape = R.shape[:-2]
        R = R.reshape(-1, 3, 3)
        B = R.shape[0]

        q = torch.zeros(B, 4, device=R.device, dtype=R.dtype)

        trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]

        # Case 1: trace > 0
        mask1 = trace > 0
        s = torch.sqrt(trace[mask1] + 1.0) * 2
        q[mask1, 0] = 0.25 * s
        q[mask1, 1] = (R[mask1, 2, 1] - R[mask1, 1, 2]) / s
        q[mask1, 2] = (R[mask1, 0, 2] - R[mask1, 2, 0]) / s
        q[mask1, 3] = (R[mask1, 1, 0] - R[mask1, 0, 1]) / s

        # Case 2: R[0,0] is largest
        mask2 = ~mask1 & (R[:, 0, 0] > R[:, 1, 1]) & (R[:, 0, 0] > R[:, 2, 2])
        s = torch.sqrt(1.0 + R[mask2, 0, 0] - R[mask2, 1, 1] - R[mask2, 2, 2]) * 2
        q[mask2, 0] = (R[mask2, 2, 1] - R[mask2, 1, 2]) / s
        q[mask2, 1] = 0.25 * s
        q[mask2, 2] = (R[mask2, 0, 1] + R[mask2, 1, 0]) / s
        q[mask2, 3] = (R[mask2, 0, 2] + R[mask2, 2, 0]) / s

        # Case 3: R[1,1] is largest
        mask3 = ~mask1 & ~mask2 & (R[:, 1, 1] > R[:, 2, 2])
        s = torch.sqrt(1.0 + R[mask3, 1, 1] - R[mask3, 0, 0] - R[mask3, 2, 2]) * 2
        q[mask3, 0] = (R[mask3, 0, 2] - R[mask3, 2, 0]) / s
        q[mask3, 1] = (R[mask3, 0, 1] + R[mask3, 1, 0]) / s
        q[mask3, 2] = 0.25 * s
        q[mask3, 3] = (R[mask3, 1, 2] + R[mask3, 2, 1]) / s

        # Case 4: R[2,2] is largest
        mask4 = ~mask1 & ~mask2 & ~mask3
        s = torch.sqrt(1.0 + R[mask4, 2, 2] - R[mask4, 0, 0] - R[mask4, 1, 1]) * 2
        q[mask4, 0] = (R[mask4, 1, 0] - R[mask4, 0, 1]) / s
        q[mask4, 1] = (R[mask4, 0, 2] + R[mask4, 2, 0]) / s
        q[mask4, 2] = (R[mask4, 1, 2] + R[mask4, 2, 1]) / s
        q[mask4, 3] = 0.25 * s

        q = q.reshape(*batch_shape, 4)
    else:
        # NumPy implementation
        batch_shape = R.shape[:-2]
        R = R.reshape(-1, 3, 3)
        B = R.shape[0]

        q = np.zeros((B, 4), dtype=R.dtype)

        for i in range(B):
            trace = R[i, 0, 0] + R[i, 1, 1] + R[i, 2, 2]

            if trace > 0:
                s = np.sqrt(trace + 1.0) * 2
                q[i, 0] = 0.25 * s
                q[i, 1] = (R[i, 2, 1] - R[i, 1, 2]) / s
                q[i, 2] = (R[i, 0, 2] - R[i, 2, 0]) / s
                q[i, 3] = (R[i, 1, 0] - R[i, 0, 1]) / s
            elif R[i, 0, 0] > R[i, 1, 1] and R[i, 0, 0] > R[i, 2, 2]:
                s = np.sqrt(1.0 + R[i, 0, 0] - R[i, 1, 1] - R[i, 2, 2]) * 2
                q[i, 0] = (R[i, 2, 1] - R[i, 1, 2]) / s
                q[i, 1] = 0.25 * s
                q[i, 2] = (R[i, 0, 1] + R[i, 1, 0]) / s
                q[i, 3] = (R[i, 0, 2] + R[i, 2, 0]) / s
            elif R[i, 1, 1] > R[i, 2, 2]:
                s = np.sqrt(1.0 + R[i, 1, 1] - R[i, 0, 0] - R[i, 2, 2]) * 2
                q[i, 0] = (R[i, 0, 2] - R[i, 2, 0]) / s
                q[i, 1] = (R[i, 0, 1] + R[i, 1, 0]) / s
                q[i, 2] = 0.25 * s
                q[i, 3] = (R[i, 1, 2] + R[i, 2, 1]) / s
            else:
                s = np.sqrt(1.0 + R[i, 2, 2] - R[i, 0, 0] - R[i, 1, 1]) * 2
                q[i, 0] = (R[i, 1, 0] - R[i, 0, 1]) / s
                q[i, 1] = (R[i, 0, 2] + R[i, 2, 0]) / s
                q[i, 2] = (R[i, 1, 2] + R[i, 2, 1]) / s
                q[i, 3] = 0.25 * s

        q = q.reshape(*batch_shape, 4)

    return q


def construct_transform_matrix(
    rotation: Union[np.ndarray, torch.Tensor],
    translation: Union[np.ndarray, torch.Tensor]
) -> Union[np.ndarray, torch.Tensor]:
    """
    Construct 4x4 transformation matrix from rotation and translation.

    Args:
        rotation: (3, 3) rotation matrix or (4,) quaternion
        translation: (3,) translation vector

    Returns:
        T: (4, 4) transformation matrix
    """
    is_torch = isinstance(rotation, torch.Tensor)

    # Handle quaternion input
    if rotation.shape[-1] == 4:
        rotation = quaternion_to_rotation_matrix(rotation)

    if is_torch:
        T = torch.eye(4, device=rotation.device, dtype=rotation.dtype)
        T[:3, :3] = rotation
        T[:3, 3] = translation
    else:
        T = np.eye(4, dtype=rotation.dtype)
        T[:3, :3] = rotation
        T[:3, 3] = translation

    return T


def apply_transform_numpy(
    points: np.ndarray,
    transform: np.ndarray
) -> np.ndarray:
    """
    Apply 4x4 transformation matrix to point cloud.

    Args:
        points: (N, 3) point cloud
        transform: (4, 4) transformation matrix

    Returns:
        transformed: (N, 3) transformed points
    """
    N = points.shape[0]

    # Convert to homogeneous coordinates
    ones = np.ones((N, 1), dtype=points.dtype)
    points_homo = np.hstack([points, ones])

    # Apply transformation
    transformed_homo = points_homo @ transform.T

    return transformed_homo[:, :3]


def invert_transform(T: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
    """
    Invert a 4x4 rigid transformation matrix.

    For rigid transforms (rotation + translation):
    T^(-1) = [R^T, -R^T @ t; 0, 1]

    Args:
        T: (4, 4) transformation matrix

    Returns:
        T_inv: (4, 4) inverse transformation
    """
    is_torch = isinstance(T, torch.Tensor)

    R = T[:3, :3]
    t = T[:3, 3]

    R_inv = R.T if not is_torch else R.transpose(0, 1)
    t_inv = -R_inv @ t

    if is_torch:
        T_inv = torch.eye(4, device=T.device, dtype=T.dtype)
    else:
        T_inv = np.eye(4, dtype=T.dtype)

    T_inv[:3, :3] = R_inv
    T_inv[:3, 3] = t_inv

    return T_inv


def compose_transforms(T1: np.ndarray, T2: np.ndarray) -> np.ndarray:
    """
    Compose two transformation matrices.

    Result applies T1 first, then T2.

    Args:
        T1: (4, 4) first transformation
        T2: (4, 4) second transformation

    Returns:
        T_composed: (4, 4) composed transformation T2 @ T1
    """
    return T2 @ T1


def euler_to_quaternion(
    euler: np.ndarray,
    order: str = 'xyz'
) -> np.ndarray:
    """
    Convert Euler angles to quaternion.

    Args:
        euler: (3,) Euler angles in radians [rx, ry, rz]
        order: Rotation order (e.g., 'xyz', 'zyx')

    Returns:
        q: (4,) quaternion [w, x, y, z]
    """
    from scipy.spatial.transform import Rotation

    r = Rotation.from_euler(order, euler)
    q = r.as_quat()  # [x, y, z, w] format

    # Convert to [w, x, y, z] format
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def quaternion_to_euler(
    q: np.ndarray,
    order: str = 'xyz'
) -> np.ndarray:
    """
    Convert quaternion to Euler angles.

    Args:
        q: (4,) quaternion [w, x, y, z]
        order: Rotation order

    Returns:
        euler: (3,) Euler angles in radians
    """
    from scipy.spatial.transform import Rotation

    # Convert to scipy format [x, y, z, w]
    q_scipy = np.array([q[1], q[2], q[3], q[0]])

    r = Rotation.from_quat(q_scipy)
    return r.as_euler(order)


def random_rotation_matrix() -> np.ndarray:
    """
    Generate a random rotation matrix.

    Uses QR decomposition of random Gaussian matrix.

    Returns:
        R: (3, 3) random rotation matrix
    """
    A = np.random.randn(3, 3)
    Q, R = np.linalg.qr(A)

    # Ensure proper rotation (det = 1)
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]

    return Q


def random_rotation_quaternion() -> np.ndarray:
    """
    Generate a random quaternion representing uniform rotation.

    Returns:
        q: (4,) unit quaternion [w, x, y, z]
    """
    # Uniform sampling on S^3
    q = np.random.randn(4)
    q = q / np.linalg.norm(q)

    # Ensure w > 0 for uniqueness
    if q[0] < 0:
        q = -q

    return q
