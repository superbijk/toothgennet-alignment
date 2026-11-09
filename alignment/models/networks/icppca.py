"""
ICPPCAAlignment - PCA pre-alignment followed by ICP refinement.

Combines PCA for coarse alignment (handles axis sign ambiguity)
with ICP for fine-grained registration.

Usage:
    from alignment.models.networks import build_model

    # With built-in templates (self-sufficient, end-to-end)
    model = build_model('icppca', templates={'U1': pts_u1, 'U2': pts_u2, ...})
    T = model.compute_transform(source, pair_class='U1')  # Uses built-in template

    # Or with explicit target (backward compatible)
    model = build_model('icppca')
    T = model.compute_transform(source, target, pair_class='U1')
"""

from typing import Optional, Dict
import numpy as np

from alignment.models.config import get_icp_params, DEFAULT_GLOBAL_SCALE
from alignment.utils.registration import icp_align, pca_prealign, chamfer_distance
from .icp import AlignmentResult


class ICPPCAAlignment:
    """
    PCA + ICP alignment model.

    Classical alignment pipeline:
    1. PCA pre-alignment (tests the 4 axis-sign combinations that are proper rotations)
    2. ICP refinement

    This is the most robust classical method, handling different
    coordinate systems and orientations.

    Args:
        global_scale: Scale factor for ICP parameters. Default uses
            DEFAULT_GLOBAL_SCALE for normalized coordinates.
        templates: Dict mapping pair_class (e.g., 'U1') to template points (N, 3).
            If provided, model becomes self-sufficient and can align without
            explicit target. Use load_all_templates() to get these.
    """

    model_name = "icppca"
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
        Compute PCA+ICP transformation matrix.

        The combined transform first applies PCA alignment,
        then ICP refinement.

        Args:
            source: (N, 3) source point cloud (preprocessed)
            target: (M, 3) target point cloud. If None, uses built-in template.
            pair_class: Tooth pair class (U1-U7) for ICP parameters and template lookup

        Returns:
            (4, 4) rigid transformation matrix (combined PCA + ICP)
        """
        target = self._get_target(target, pair_class)

        # PCA pre-alignment (handles axis sign ambiguity)
        pca_result = pca_prealign(source, target, return_transform=True)
        pca_T = pca_result.transformation
        source_pca = pca_result.aligned_points

        # ICP refinement
        params = get_icp_params(pair_class, scaled=True)
        icp_result = icp_align(
            source_pca, target,
            max_correspondence=params['max_correspondence'],
            voxel_size=params['voxel_size'],
            compute_cd=False,
        )

        # Combined transform: ICP @ PCA
        # source → PCA → ICP → aligned
        combined_T = (icp_result.transformation @ pca_T).astype(np.float32)

        return combined_T

    def compute_transform_with_proposal(
        self,
        source: np.ndarray,
        pair_class: str,
        proposal_R: np.ndarray,
    ) -> np.ndarray:
        """PCA-ICP with PointNet proposal: snap to nearest PCA candidate.

        Instead of picking the PCA sign combination with lowest CD to template,
        pick the one whose rotation is closest (geodesic) to proposal_R from PointNet.
        Then ICP refines as usual.

        Args:
            source: (N, 3) preprocessed source points
            pair_class: Tooth pair class (U1-U7)
            proposal_R: (3, 3) rotation matrix from PointNet (coarse alignment)

        Returns:
            (4, 4) rigid transformation matrix (snapped PCA + ICP)
        """
        target = self._get_target(None, pair_class)

        # Get the 4 proper PCA candidates (det +1; see pca_prealign)
        candidates = pca_prealign(source, target, return_all_candidates=True)

        # Snap: pick candidate with smallest geodesic distance to proposal_R.
        # arccos((trace - 1) / 2) is the rotation angle only for a proper rotation,
        # so a candidate with det <= 0 (a reflection) is never chosen.
        best_idx = 0
        best_dist = float('inf')
        for k, c in enumerate(candidates):
            if np.linalg.det(c['R']) <= 0:
                continue
            R_diff = proposal_R.T @ c['R']
            trace = np.clip(np.trace(R_diff), -1.0, 3.0)
            geodesic = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
            if geodesic < best_dist:
                best_dist = geodesic
                best_idx = k

        # Apply selected PCA candidate
        pca_T = candidates[best_idx]['T']
        source_pca = candidates[best_idx]['aligned']

        # ICP refinement
        params = get_icp_params(pair_class, scaled=True)
        icp_result = icp_align(
            source_pca, target,
            max_correspondence=params['max_correspondence'],
            voxel_size=params['voxel_size'],
            compute_cd=False,
        )

        combined_T = (icp_result.transformation @ pca_T).astype(np.float32)
        return combined_T

    def align(
        self,
        source: np.ndarray,
        target: np.ndarray = None,
        pair_class: str = 'U1',
        compute_cd: bool = True,
    ) -> AlignmentResult:
        """
        Align source to target using PCA+ICP.

        Args:
            source: (N, 3) source point cloud (preprocessed)
            target: (M, 3) target point cloud. If None, uses built-in template.
            pair_class: Tooth pair class (U1-U7) for ICP parameters and template lookup
            compute_cd: Whether to compute Chamfer Distance

        Returns:
            AlignmentResult with aligned points and transformation
        """
        target = self._get_target(target, pair_class)

        # Compute combined transform
        T = self.compute_transform(source, target, pair_class)

        # Apply transform
        aligned = self.apply_transform(source, T)

        # Compute CD if requested
        cd = chamfer_distance(aligned, target) if compute_cd else None

        return AlignmentResult(
            aligned_points=aligned,
            transformation=T,
            chamfer_distance=cd,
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
