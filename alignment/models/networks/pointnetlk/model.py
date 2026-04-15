"""
AlignmentPointNetLK - PointNetLK learned pairwise registration.

Wraps the official PointNetLK implementation (Aoki et al., CVPR 2019)
from sources/pointnetlk/ptlk/ with our AlignmentModelBase interface.

Official code: https://github.com/hmgoforth/PointNetLK

Architecture (from official repo):
- PointNet_features: 3→64→64→128→1024 with max pooling (no STN)
- PointLK: Lucas-Kanade in feature space with SE(3) twist parameterization
  - Encode template once, compute Jacobian once (inverse composition)
  - Iteratively solve dx = -pinv(J) @ (f(transformed_source) - f(template))
  - Update transform via SE(3) exponential map: g = exp(dx) @ g

Components inherited from official source:
| Component | Source file | Used as-is? |
|---|---|---|
| PointNet_features | ptlk/pointnet.py | Yes |
| PointLK (LK solver) | ptlk/pointlk.py | Yes |
| se3 (Lie algebra) | ptlk/se3.py | Yes |
| so3 (rotation) | ptlk/so3.py | Yes |
| sinc (numerics) | ptlk/sinc.py | Yes |
| invmat (matrix inv) | ptlk/invmat.py | Yes |

Modifications (this file only):
- Wrap in AlignmentModelBase for unified interface
- Template storage as registered buffers
- forward(source, class_idx) adapter → PointLK.do_forward(template, source)
- Extract 4x4 SE(3) transform from model.g → decompose to R (3x3) + t (3,)
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict

from ..base import AlignmentModelBase
from ..utils import apply_transform_4x4
from ._pointnet import PointNet_features, symfn_max
from ._pointlk import PointLK


# Pair class to index mapping
_PAIR_CLASS_TO_IDX = {f'U{i+1}': i for i in range(7)}


class AlignmentPointNetLK(AlignmentModelBase):
    """
    PointNetLK learned pairwise registration for tooth alignment.

    Uses the official Lucas-Kanade algorithm in PointNet feature space.
    The model takes both source and template as input (template from buffers).
    """

    model_name = "pointnetlk"

    def __init__(
        self,
        feature_dim: int = 1024,
        max_iter: int = 10,
        delta: float = 1.0e-2,
        learn_delta: bool = False,
        num_classes: int = 7,
        # Accept and ignore extra kwargs for compatibility with build_model
        use_6d_rotation: bool = True,
        dropout: float = 0.0,
        class_embedding_dim: int = 64,
        **kwargs,
    ):
        # PointNetLK uses SE(3) internally, but we set use_6d_rotation=True
        # for interface compatibility (output is decomposed from 4x4 anyway)
        super().__init__(use_6d_rotation=use_6d_rotation)

        self.max_iter = max_iter
        self.num_classes = num_classes

        # Official PointNet feature extractor (no STN, max pooling)
        ptnet = PointNet_features(
            dim_k=feature_dim,
            use_tnet=False,
            sym_fn=symfn_max,
        )

        # Official PointLK module (Lucas-Kanade in feature space)
        self.pointlk = PointLK(
            ptnet=ptnet,
            delta=delta,
            learn_delta=learn_delta,
        )

        # Template buffers
        self._templates_set = False

    def set_templates(self, templates: Dict[str, np.ndarray]):
        """Store class templates as registered buffers."""
        for pair_class, points in templates.items():
            idx = _PAIR_CLASS_TO_IDX.get(pair_class)
            if idx is not None:
                buf_name = f'template_{idx}'
                pts = torch.from_numpy(points).float()
                self.register_buffer(buf_name, pts)
        self._templates_set = True

    def _get_template_batch(self, class_idx: torch.Tensor) -> torch.Tensor:
        """Look up templates for a batch of class indices."""
        templates = []
        for idx in class_idx:
            buf_name = f'template_{idx.item()}'
            tpl = getattr(self, buf_name)
            templates.append(tpl)
        return torch.stack(templates, dim=0)

    def forward(
        self, source: torch.Tensor, class_idx: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass using Lucas-Kanade registration.

        Args:
            source: (B, N, 3) input point cloud (preprocessed, possibly augmented)
            class_idx: (B,) tooth class indices (0-6)

        Returns:
            Dict with aligned, rotation, translation, transform, rotation_matrix
        """
        B = source.shape[0]
        device = source.device

        # Get templates for this batch
        template = self._get_template_batch(class_idx)  # (B, N, 3)

        # Run official PointLK: template=p0, source=p1
        # PointLK.do_forward handles zero-mean centering internally
        r = PointLK.do_forward(
            self.pointlk, template, source,
            maxiter=self.max_iter,
            xtol=1.0e-7,
            p0_zero_mean=True,
            p1_zero_mean=True,
        )

        # Extract the estimated 4x4 SE(3) transform
        # model.g maps source → template (i.e., aligns source to template)
        g = self.pointlk.g  # (B, 4, 4)

        # Apply transform to source to get aligned points
        aligned = apply_transform_4x4(source, g)  # (B, N, 3)

        # Decompose g into rotation matrix and translation
        rotation_matrix = g[:, :3, :3]  # (B, 3, 3)
        translation = g[:, :3, 3]  # (B, 3)

        # Convert rotation matrix to 6D representation for output compatibility
        rotation_6d = rotation_matrix[:, :, :2].reshape(B, 6)

        return {
            'aligned': aligned,
            'rotation': rotation_6d,
            'translation': translation,
            'transform': g,
            'rotation_matrix': rotation_matrix,
            'feature_residual': r,  # (B, K) LK feature residual for official loss
        }
