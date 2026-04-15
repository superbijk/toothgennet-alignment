"""
gPCA-ICP: PointNet-guided PCA-ICP alignment.

Two-stage method:
1. Pre-trained PointNet predicts coarse canonical orientation
2. PCA-ICP with identity snap selects nearest PCA candidate + ICP refinement

No additional training required. Reuses existing PointNet checkpoint.

Usage:
    from alignment.models.networks import build_model

    model = build_model('pcaicp_pointnet', templates=templates)
    model.load_pointnet(pointnet_checkpoint_path)
    T = model.compute_transform(source, pair_class='U6')
"""

from typing import Dict
import numpy as np
import torch

from alignment.models.config import DEFAULT_GLOBAL_SCALE
from .icppca import ICPPCAAlignment
from .icp import AlignmentResult


class PCAICPPointNet:
    """gPCA-ICP: PointNet guides PCA candidate selection, then ICP refines.

    Classical model that uses a frozen PointNet for coarse orientation only.
    The PointNet is not trained here. It is loaded from an existing checkpoint.
    """

    model_name = "pcaicp_pointnet"
    is_classical = True

    def __init__(
        self,
        global_scale: float = DEFAULT_GLOBAL_SCALE,
        templates: Dict[str, np.ndarray] = None,
        **kwargs,
    ):
        self.global_scale = global_scale
        self.templates = templates or {}
        self.icppca = ICPPCAAlignment(global_scale=global_scale, templates=self.templates)
        self.pointnet = None
        self.device = torch.device('cpu')

    def load_pointnet(self, checkpoint_path: str, device: torch.device = None):
        """Load pre-trained PointNet for coarse alignment."""
        from .pointnet import AlignmentPointNet

        if device:
            self.device = device

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        state_dict = checkpoint.get('model_state_dict', checkpoint)

        self.pointnet = AlignmentPointNet()
        self.pointnet.load_state_dict(state_dict)
        self.pointnet = self.pointnet.to(self.device)
        self.pointnet.eval()

    def _get_pointnet_rotation(self, source: np.ndarray, pair_class: str) -> np.ndarray:
        """Run PointNet to get coarse rotation matrix."""
        if self.pointnet is None:
            raise RuntimeError("PointNet not loaded. Call load_pointnet() first.")

        if len(source) > 2048:
            idx = np.random.choice(len(source), 2048, replace=False)
            pts = source[idx]
        else:
            pts = source

        pts_tensor = torch.from_numpy(pts).float().unsqueeze(0).to(self.device)
        pair_classes = ['U1', 'U2', 'U3', 'U4', 'U5', 'U6', 'U7']
        class_idx = pair_classes.index(pair_class) if pair_class in pair_classes else 0
        class_tensor = torch.tensor([class_idx], dtype=torch.long, device=self.device)

        with torch.no_grad():
            result = self.pointnet(pts_tensor, class_tensor)

        R = result['rotation_matrix'].squeeze(0).cpu().numpy()
        return R

    def compute_transform(
        self,
        source: np.ndarray,
        target: np.ndarray = None,
        pair_class: str = 'U1',
    ) -> np.ndarray:
        """Compute gPCA-ICP transformation.

        1. PointNet predicts coarse rotation
        2. PCA-ICP snaps to nearest candidate via geodesic distance
        3. ICP refines

        Args:
            source: (N, 3) preprocessed source points
            target: ignored (uses templates)
            pair_class: Tooth class (U1-U7)

        Returns:
            (4, 4) rigid transformation matrix
        """
        proposal_R = self._get_pointnet_rotation(source, pair_class)
        T = self.icppca.compute_transform_with_proposal(source, pair_class, proposal_R)
        return T

    def align(
        self,
        source: np.ndarray,
        target: np.ndarray = None,
        pair_class: str = 'U1',
        compute_cd: bool = True,
    ) -> AlignmentResult:
        """Align source to canonical pose using gPCA-ICP."""
        from alignment.utils.registration import chamfer_distance as cd_fn
        from alignment.utils.transforms import apply_transform_numpy

        T = self.compute_transform(source, target, pair_class)
        aligned = apply_transform_numpy(source, T)

        cd = None
        if compute_cd:
            template = self.templates.get(pair_class)
            if template is not None:
                cd = cd_fn(aligned, template)

        return AlignmentResult(
            aligned_points=aligned,
            transformation=T,
            chamfer_distance=cd,
        )
