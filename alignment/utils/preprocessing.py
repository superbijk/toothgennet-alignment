"""
Preprocessing module for tooth point cloud normalization.

This module handles the deterministic preprocessing stage:
1. Load point cloud from HDF5
2. Center at origin
3. Scale to normalized size
4. Optional sagittal flip for left-side teeth
5. Subsample to target point count
"""

import numpy as np
import h5py
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional, Union

# Left-side teeth that need sagittal flip to match right-side templates
LEFT_TEETH = [
    '21', '22', '23', '24', '25', '26', '27', '28',  # Upper left
    '31', '32', '33', '34', '35', '36', '37', '38',  # Lower left
]

# =============================================================================
# FDI to Pair Class Mapping
# =============================================================================
# FDI Numbering System:
#   Quadrant 1 (11-18): Upper Right
#   Quadrant 2 (21-28): Upper Left
#   Quadrant 3 (31-38): Lower Left
#   Quadrant 4 (41-48): Lower Right
#
# Pair Classes group symmetric teeth (same anatomy after sagittal flip):
#   U1 = Upper Central Incisor (11, 21)
#   U2 = Upper Lateral Incisor (12, 22)
#   U3 = Upper Canine (13, 23)
#   U4 = Upper First Premolar (14, 24)
#   U5 = Upper Second Premolar (15, 25)
#   U6 = Upper First Molar (16, 26)
#   U7 = Upper Second Molar (17, 27)
#   U8 = Upper Third Molar/Wisdom (18, 28)
#   L1-L8 = Lower equivalents (31-38, 41-48)
# =============================================================================

FDI_TO_PAIR_CLASS = {
    # Upper Right (Quadrant 1)
    '11': 'U1', '12': 'U2', '13': 'U3', '14': 'U4',
    '15': 'U5', '16': 'U6', '17': 'U7', '18': 'U8',
    # Upper Left (Quadrant 2)
    '21': 'U1', '22': 'U2', '23': 'U3', '24': 'U4',
    '25': 'U5', '26': 'U6', '27': 'U7', '28': 'U8',
    # Lower Left (Quadrant 3)
    '31': 'L1', '32': 'L2', '33': 'L3', '34': 'L4',
    '35': 'L5', '36': 'L6', '37': 'L7', '38': 'L8',
    # Lower Right (Quadrant 4)
    '41': 'L1', '42': 'L2', '43': 'L3', '44': 'L4',
    '45': 'L5', '46': 'L6', '47': 'L7', '48': 'L8',
}

PAIR_CLASS_TO_FDI = {
    'U1': ['11', '21'], 'U2': ['12', '22'], 'U3': ['13', '23'], 'U4': ['14', '24'],
    'U5': ['15', '25'], 'U6': ['16', '26'], 'U7': ['17', '27'], 'U8': ['18', '28'],
    'L1': ['31', '41'], 'L2': ['32', '42'], 'L3': ['33', '43'], 'L4': ['34', '44'],
    'L5': ['35', '45'], 'L6': ['36', '46'], 'L7': ['37', '47'], 'L8': ['38', '48'],
}

ALL_PAIR_CLASSES = ['U1', 'U2', 'U3', 'U4', 'U5', 'U6', 'U7', 'U8',
                    'L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'L7', 'L8']

# Pair class to index (for model class conditioning)
# Using only upper teeth (U1-U7) for current training
UPPER_PAIR_CLASSES = ['U1', 'U2', 'U3', 'U4', 'U5', 'U6', 'U7']
PAIR_CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(UPPER_PAIR_CLASSES)}

# Sagittal reflection matrix (flip X-axis)
SAGITTAL_REFLECTION_MATRIX = np.array([
    [-1, 0, 0, 0],
    [ 0, 1, 0, 0],
    [ 0, 0, 1, 0],
    [ 0, 0, 0, 1]
], dtype=np.float64)


def compute_global_scale(metadata_csv_path: Union[str, Path]) -> Tuple[float, float]:
    """
    Compute global scale factor from metadata CSV.

    The scale factor normalizes all meshes so the largest one
    fits within approximately unit size.

    Args:
        metadata_csv_path: Path to metadata.csv file

    Returns:
        global_scale: Scale factor (1.0 / max_span)
        max_span: Maximum span_centroid in dataset
    """
    df = pd.read_csv(metadata_csv_path)
    max_span = df['span_centroid'].max()
    global_scale = 1.0 / max_span
    return global_scale, max_span


def load_points_from_hdf5(
    hdf5_path: Union[str, Path],
    tooth_num: str,
    mesh_stem: str,
    n_points: int = 15000
) -> np.ndarray:
    """
    Load sampled points from HDF5 file.

    Args:
        hdf5_path: Path to HDF5 file
        tooth_num: FDI tooth number (e.g., '11', '21')
        mesh_stem: Mesh identifier (e.g., 'SI19V0MY_upper')
        n_points: Expected number of points (for key construction)

    Returns:
        points: (N, 3) float32 array of point coordinates
    """
    key = f'sampled_points_{n_points // 1000}k'
    with h5py.File(hdf5_path, 'r') as f:
        points = f[tooth_num][mesh_stem][key][:]
    return points.astype(np.float32)


def normalize_point_cloud(
    points: np.ndarray,
    global_scale: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Normalize point cloud: center at origin and scale.

    The transformation order is:
    1. Subtract centroid (center at origin)
    2. Multiply by global scale

    Args:
        points: (N, 3) point cloud
        global_scale: Pre-computed global scale factor

    Returns:
        normalized_points: (N, 3) centered and scaled points
        transform_matrix: (4, 4) preprocessing transformation matrix
    """
    # Compute centroid
    centroid = points.mean(axis=0)

    # Center points
    centered = points - centroid

    # Scale points
    scaled = centered * global_scale

    # Build transformation matrix
    # The transform T satisfies: p_normalized = (p_raw - centroid) * scale
    # Which can be written as: p_normalized = p_raw * scale - centroid * scale
    # In matrix form with homogeneous coordinates:
    # [x']   [s 0 0 -cx*s] [x]
    # [y'] = [0 s 0 -cy*s] [y]
    # [z']   [0 0 s -cz*s] [z]
    # [1 ]   [0 0 0  1   ] [1]

    T = np.eye(4, dtype=np.float64)
    T[0, 0] = T[1, 1] = T[2, 2] = global_scale
    T[0, 3] = -centroid[0] * global_scale
    T[1, 3] = -centroid[1] * global_scale
    T[2, 3] = -centroid[2] * global_scale

    return scaled.astype(np.float32), T


def apply_sagittal_flip(
    points: np.ndarray,
    transform_matrix: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply sagittal plane reflection (flip X-axis).

    Used for left-side teeth to match right-side templates.

    Args:
        points: (N, 3) point cloud
        transform_matrix: (4, 4) current transformation matrix

    Returns:
        flipped_points: (N, 3) X-flipped points
        updated_transform: (4, 4) transformation including flip
    """
    # Flip X coordinate
    flipped = points.copy()
    flipped[:, 0] = -flipped[:, 0]

    # Update transformation matrix
    # The flip is applied after the current transform
    updated_transform = SAGITTAL_REFLECTION_MATRIX @ transform_matrix

    return flipped.astype(np.float32), updated_transform


def subsample_points(
    points: np.ndarray,
    n_target: int = 2048,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Randomly subsample point cloud to target count.

    Args:
        points: (N, 3) point cloud
        n_target: Target number of points
        seed: Random seed for reproducibility

    Returns:
        subsampled: (n_target, 3) subsampled points
    """
    rng = np.random.default_rng(seed) if seed is not None else np.random

    n_points = len(points)

    if n_points >= n_target:
        indices = rng.choice(n_points, n_target, replace=False)
    else:
        indices = rng.choice(n_points, n_target, replace=True)

    return points[indices].astype(np.float32)


def fdi_to_pair_class(tooth_class: str) -> str:
    """
    Convert FDI tooth number to pair class.

    Handles both FDI format ('16', '21') and already-converted pair class ('U6', 'L1').

    Args:
        tooth_class: FDI number or pair class

    Returns:
        pair_class: e.g., 'U6', 'U1', 'L3'
    """
    # Already a pair class?
    if tooth_class in ALL_PAIR_CLASSES:
        return tooth_class

    # Try FDI lookup
    return FDI_TO_PAIR_CLASS.get(str(tooth_class), tooth_class)


def is_left_tooth(tooth_num: str) -> bool:
    """Check if tooth is on the left side (needs flipping)."""
    return str(tooth_num) in LEFT_TEETH
