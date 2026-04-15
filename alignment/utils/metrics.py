"""
Evaluation metrics for tooth alignment.

Provides functions to measure alignment quality including:
- Chamfer distance
- Rotation error
- Translation error
- RMSE
"""

import numpy as np
import torch
from typing import Union, Tuple
from scipy.spatial import cKDTree


def compute_chamfer_numpy(
    source: np.ndarray,
    target: np.ndarray,
    return_details: bool = False
) -> Union[float, Tuple[float, float, float]]:
    """
    Compute Chamfer distance between two point clouds using numpy/scipy.

    Uses KD-tree for efficient nearest neighbor search.

    Args:
        source: (N, 3) source point cloud
        target: (M, 3) target point cloud
        return_details: If True, return directional distances

    Returns:
        cd: Chamfer distance
        If return_details: (cd, mean_s2t, mean_t2s)
    """
    # Build KD-trees
    tree_source = cKDTree(source)
    tree_target = cKDTree(target)

    # Source to target distances
    dist_s2t, _ = tree_target.query(source)
    mean_s2t = np.mean(dist_s2t ** 2)

    # Target to source distances
    dist_t2s, _ = tree_source.query(target)
    mean_t2s = np.mean(dist_t2s ** 2)

    cd = mean_s2t + mean_t2s

    if return_details:
        return cd, mean_s2t, mean_t2s
    return cd


def compute_rotation_error(
    pred_quat: Union[np.ndarray, torch.Tensor],
    gt_quat: Union[np.ndarray, torch.Tensor]
) -> Union[float, torch.Tensor]:
    """
    Compute rotation error in degrees.

    The rotation error is the angle of the difference rotation:
    error = angle(q_pred^(-1) * q_gt)

    Args:
        pred_quat: Predicted quaternion [w, x, y, z]
        gt_quat: Ground truth quaternion [w, x, y, z]

    Returns:
        error: Rotation error in degrees
    """
    is_torch = isinstance(pred_quat, torch.Tensor)

    # Quaternion dot product gives cos(angle/2)
    if is_torch:
        dot = torch.sum(pred_quat * gt_quat, dim=-1)
        dot = torch.clamp(torch.abs(dot), -1, 1)
        angle_rad = 2 * torch.acos(dot)
        return torch.rad2deg(angle_rad)
    else:
        dot = np.sum(pred_quat * gt_quat, axis=-1)
        dot = np.clip(np.abs(dot), -1, 1)
        angle_rad = 2 * np.arccos(dot)
        return np.degrees(angle_rad)


def compute_translation_error(
    pred_trans: Union[np.ndarray, torch.Tensor],
    gt_trans: Union[np.ndarray, torch.Tensor]
) -> Union[float, torch.Tensor]:
    """
    Compute translation error (L2 distance).

    Args:
        pred_trans: (3,) or (B, 3) predicted translation
        gt_trans: (3,) or (B, 3) ground truth translation

    Returns:
        error: L2 distance between translations
    """
    is_torch = isinstance(pred_trans, torch.Tensor)

    if is_torch:
        return torch.norm(pred_trans - gt_trans, dim=-1)
    else:
        return np.linalg.norm(pred_trans - gt_trans, axis=-1)


def compute_rmse(
    source: np.ndarray,
    target: np.ndarray,
    bidirectional: bool = True
) -> Union[float, Tuple[float, float, float]]:
    """
    Compute RMSE between point clouds.

    For corresponding points, this is the standard RMSE.
    For non-corresponding, this uses nearest neighbor matching.

    Args:
        source: (N, 3) source point cloud
        target: (M, 3) target point cloud
        bidirectional: If True, compute bidirectional RMSE

    Returns:
        rmse: RMSE value
        If bidirectional: (mean_rmse, forward_rmse, backward_rmse)
    """
    tree_source = cKDTree(source)
    tree_target = cKDTree(target)

    # Forward RMSE: source -> target
    dist_s2t, _ = tree_target.query(source)
    forward_rmse = np.sqrt(np.mean(dist_s2t ** 2))

    if not bidirectional:
        return forward_rmse

    # Backward RMSE: target -> source
    dist_t2s, _ = tree_source.query(target)
    backward_rmse = np.sqrt(np.mean(dist_t2s ** 2))

    mean_rmse = (forward_rmse + backward_rmse) / 2

    return mean_rmse, forward_rmse, backward_rmse


def compute_hausdorff_distance(
    source: np.ndarray,
    target: np.ndarray
) -> Tuple[float, float, float]:
    """
    Compute Hausdorff distance between point clouds.

    Hausdorff = max(max(min_dist(s -> t)), max(min_dist(t -> s)))

    Args:
        source: (N, 3) source point cloud
        target: (M, 3) target point cloud

    Returns:
        hausdorff: Hausdorff distance
        max_s2t: Maximum source to target distance
        max_t2s: Maximum target to source distance
    """
    tree_source = cKDTree(source)
    tree_target = cKDTree(target)

    # Max distance: source -> target
    dist_s2t, _ = tree_target.query(source)
    max_s2t = np.max(dist_s2t)

    # Max distance: target -> source
    dist_t2s, _ = tree_source.query(target)
    max_t2s = np.max(dist_t2s)

    hausdorff = max(max_s2t, max_t2s)

    return hausdorff, max_s2t, max_t2s


def compute_coverage(
    source: np.ndarray,
    target: np.ndarray,
    threshold: float = 0.01
) -> float:
    """
    Compute coverage metric.

    Measures what fraction of target points have a source
    point within a threshold distance.

    Args:
        source: (N, 3) source point cloud
        target: (M, 3) target point cloud
        threshold: Distance threshold

    Returns:
        coverage: Fraction of target points covered [0, 1]
    """
    tree_source = cKDTree(source)
    dist, _ = tree_source.query(target)
    covered = np.sum(dist < threshold)
    return covered / len(target)


def evaluate_alignment(
    pred_points: np.ndarray,
    target_points: np.ndarray,
    pred_quat: np.ndarray = None,
    gt_quat: np.ndarray = None,
    pred_trans: np.ndarray = None,
    gt_trans: np.ndarray = None
) -> dict:
    """
    Comprehensive alignment evaluation.

    Args:
        pred_points: (N, 3) predicted/aligned points
        target_points: (M, 3) ground truth canonical points
        pred_quat: (4,) predicted quaternion
        gt_quat: (4,) ground truth quaternion
        pred_trans: (3,) predicted translation
        gt_trans: (3,) ground truth translation

    Returns:
        metrics: Dictionary with all computed metrics
    """
    metrics = {}

    # Chamfer distance
    cd, cd_s2t, cd_t2s = compute_chamfer_numpy(pred_points, target_points, return_details=True)
    metrics['chamfer_distance'] = cd
    metrics['chamfer_s2t'] = cd_s2t
    metrics['chamfer_t2s'] = cd_t2s

    # RMSE
    rmse, rmse_fwd, rmse_bwd = compute_rmse(pred_points, target_points, bidirectional=True)
    metrics['rmse'] = rmse
    metrics['rmse_forward'] = rmse_fwd
    metrics['rmse_backward'] = rmse_bwd

    # Hausdorff
    hausdorff, h_s2t, h_t2s = compute_hausdorff_distance(pred_points, target_points)
    metrics['hausdorff'] = hausdorff
    metrics['hausdorff_s2t'] = h_s2t
    metrics['hausdorff_t2s'] = h_t2s

    # Coverage at different thresholds
    for thresh in [0.01, 0.02, 0.05]:
        metrics[f'coverage_{thresh}'] = compute_coverage(pred_points, target_points, thresh)

    # Pose errors (if ground truth available)
    if pred_quat is not None and gt_quat is not None:
        metrics['rotation_error_deg'] = float(compute_rotation_error(pred_quat, gt_quat))

    if pred_trans is not None and gt_trans is not None:
        metrics['translation_error'] = float(compute_translation_error(pred_trans, gt_trans))

    return metrics


class MetricsTracker:
    """
    Track and aggregate metrics over multiple samples.
    """

    def __init__(self):
        self.metrics = {}
        self.counts = {}

    def update(self, new_metrics: dict, count: int = 1):
        """Add new metrics to running totals."""
        for key, value in new_metrics.items():
            if key not in self.metrics:
                self.metrics[key] = 0.0
                self.counts[key] = 0
            self.metrics[key] += value * count
            self.counts[key] += count

    def get_average(self) -> dict:
        """Get average metrics."""
        return {key: self.metrics[key] / self.counts[key]
                for key in self.metrics}

    def reset(self):
        """Reset all metrics."""
        self.metrics = {}
        self.counts = {}

    def __str__(self):
        avg = self.get_average()
        lines = [f"{key}: {value:.6f}" for key, value in sorted(avg.items())]
        return "\n".join(lines)
