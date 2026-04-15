"""
ICPAlignment - Classical ICP alignment as a model.

Wraps Open3D ICP alignment with the same interface as neural models,
allowing unified usage in training and analysis scripts.

Usage:
    from alignment.models.networks import build_model

    # With built-in templates (self-sufficient, end-to-end)
    model = build_model('icp', templates={'U1': pts_u1, 'U2': pts_u2, ...})
    T = model.compute_transform(source, pair_class='U1')  # Uses built-in template

    # Or with explicit target (backward compatible)
    model = build_model('icp')
    T = model.compute_transform(source, target, pair_class='U1')
"""

from dataclasses import dataclass
from typing import Optional, Dict
import numpy as np

from alignment.models.config import get_icp_params, DEFAULT_GLOBAL_SCALE
from alignment.utils.registration import icp_align, chamfer_distance


@dataclass
class AlignmentResult:
    """Result of alignment operation.

    Attributes:
        aligned_points: (N, 3) aligned source points
        transformation: (4, 4) rigid transformation matrix
        chamfer_distance: CD after alignment (optional)
    """
    aligned_points: np.ndarray
    transformation: np.ndarray
    chamfer_distance: Optional[float] = None


class ICPAlignment:
    """
    ICP alignment model.

    Classical point-to-point ICP alignment wrapped as a model.
    No training required - just computes transforms.

    This model operates on normalized coordinates (already preprocessed
    with centering, scaling, and sagittal flip).

    Args:
        global_scale: Scale factor for ICP parameters. Default uses
            DEFAULT_GLOBAL_SCALE for normalized coordinates.
        templates: Dict mapping pair_class (e.g., 'U1') to template points (N, 3).
            If provided, model becomes self-sufficient and can align without
            explicit target. Use load_all_templates() to get these.
    """

    model_name = "icp"
    is_classical = True  # Classical method, no neural network

    def __init__(
        self,
        global_scale: float = DEFAULT_GLOBAL_SCALE,
        templates: Dict[str, np.ndarray] = None,
    ):
        self.global_scale = global_scale
        self.templates = templates or {}

    def _get_target(self, target: np.ndarray, pair_class: str) -> np.ndarray:
        """Get target points - use built-in template if target not provided."""
        if target is not None:
            return target
        if pair_class not in self.templates:
            raise ValueError(
                f"No template for {pair_class}. Either pass target explicitly "
                f"or initialize model with templates=load_all_templates()"
            )
        return self.templates[pair_class]

    def compute_transform(
        self,
        source: np.ndarray,
        target: np.ndarray = None,
        pair_class: str = 'U1',
    ) -> np.ndarray:
        """
        Compute ICP transformation matrix.

        Args:
            source: (N, 3) source point cloud (preprocessed)
            target: (M, 3) target point cloud. If None, uses built-in template.
            pair_class: Tooth pair class (U1-U7) for ICP parameters and template lookup

        Returns:
            (4, 4) rigid transformation matrix
        """
        target = self._get_target(target, pair_class)

        # Get scaled ICP parameters
        params = get_icp_params(pair_class, scaled=True)

        result = icp_align(
            source, target,
            max_correspondence=params['max_correspondence'],
            voxel_size=params['voxel_size'],
            compute_cd=False,
        )

        return result.transformation.astype(np.float32)

    def align(
        self,
        source: np.ndarray,
        target: np.ndarray = None,
        pair_class: str = 'U1',
        compute_cd: bool = True,
    ) -> AlignmentResult:
        """
        Align source to target using ICP.

        Args:
            source: (N, 3) source point cloud (preprocessed)
            target: (M, 3) target point cloud. If None, uses built-in template.
            pair_class: Tooth pair class (U1-U7) for ICP parameters and template lookup
            compute_cd: Whether to compute Chamfer Distance

        Returns:
            AlignmentResult with aligned points and transformation
        """
        target = self._get_target(target, pair_class)

        # Get scaled ICP parameters
        params = get_icp_params(pair_class, scaled=True)

        result = icp_align(
            source, target,
            max_correspondence=params['max_correspondence'],
            voxel_size=params['voxel_size'],
            compute_cd=compute_cd,
        )

        return AlignmentResult(
            aligned_points=result.aligned_points,
            transformation=result.transformation.astype(np.float32),
            chamfer_distance=result.chamfer_distance,
        )

    @staticmethod
    def apply_transform(points: np.ndarray, T: np.ndarray) -> np.ndarray:
        """
        Apply 4x4 transformation to points.

        Args:
            points: (N, 3) point cloud
            T: (4, 4) transformation matrix

        Returns:
            (N, 3) transformed points
        """
        R = T[:3, :3]
        t = T[:3, 3]
        return (points @ R.T + t).astype(np.float32)
