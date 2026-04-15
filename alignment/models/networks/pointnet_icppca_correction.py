"""
PointNetICPPCACorrection - PointNet -> PCA-ICP -> PointNet Residual.

3-stage sequential alignment pipeline:
  Stage 1 (frozen): Pre-trained PointNet for coarse canonical alignment.
      Handles arbitrary orientations, eliminates 180 deg PCA sign ambiguity.
  Stage 2 (classical): PCA-ICP refinement from Stage 1 output.
      Reliable because PointNet already gave correct coarse orientation.
  Stage 3 (trainable): PointNet residual correction for final fine alignment.

All 3 stages run sequentially in forward(). Stage 1 is frozen (no grad).
Stage 2 runs per-sample on CPU (Open3D ICP). Only Stage 3 receives gradients.

No caching: points are randomly subsampled each epoch, so Stage 1+2 transforms
differ each time. The full pipeline runs every step.

Inference:
  preprocess(source) -> Stage1(PointNet) -> Stage2(PCA-ICP) -> Stage3(NN) -> aligned
"""

from typing import Dict
import numpy as np
import torch

from alignment.models.config import DEFAULT_GLOBAL_SCALE
from .icppca import ICPPCAAlignment
from .pointnet import AlignmentPointNet
from .base import AlignmentModelBase
from .utils import apply_transform_4x4


_PAIR_CLASS_TO_IDX = {f'U{i+1}': i for i in range(7)}
_IDX_TO_PAIR_CLASS = {v: k for k, v in _PAIR_CLASS_TO_IDX.items()}


class PointNetICPPCACorrection(AlignmentModelBase):
    """
    3-stage alignment: PointNet -> PCA-ICP -> PointNet Residual.

    Stage 1 is frozen (pre-trained PointNet, loaded from checkpoint).
    Stage 2 is deterministic (PCA-ICP against class templates).
    Only Stage 3 is trainable.
    """

    model_name = "pointnet_icppca_correction"
    is_classical = False

    def __init__(
        self,
        feature_dim: int = 1024,
        dropout: float = 0.3,
        use_6d_rotation: bool = True,
        num_classes: int = 7,
        class_embedding_dim: int = 64,
        global_scale: float = DEFAULT_GLOBAL_SCALE,
        templates: Dict[str, np.ndarray] = None,
        stage1_checkpoint: str = None,
    ):
        super().__init__(use_6d_rotation=use_6d_rotation)

        # Stage 1: Pre-trained PointNet (frozen after load_stage1)
        self.stage1 = AlignmentPointNet(
            feature_dim=feature_dim,
            dropout=0.0,
            use_6d_rotation=use_6d_rotation,
            num_classes=num_classes,
            class_embedding_dim=class_embedding_dim,
        )

        # Stage 2: PCA-ICP (classical, deterministic)
        self.stage2_icppca = ICPPCAAlignment(
            global_scale=global_scale,
            templates=templates,
        )
        self.templates = templates or {}

        # Stage 3: PointNet residual correction (trainable)
        self.stage3 = AlignmentPointNet(
            feature_dim=feature_dim,
            dropout=dropout,
            use_6d_rotation=use_6d_rotation,
            num_classes=num_classes,
            class_embedding_dim=class_embedding_dim,
        )

        self.global_scale = global_scale
        self._stage1_checkpoint = stage1_checkpoint
        self._stage1_loaded = False

    def load_stage1(self, checkpoint_path=None):
        """Load pre-trained Stage 1 weights and freeze."""
        path = checkpoint_path or self._stage1_checkpoint
        if path is None:
            print("  WARNING: No Stage 1 checkpoint. Stage 1 is random.")
            return

        state = torch.load(path, map_location='cpu')
        model_state = state.get('model_state_dict', state)

        self.stage1.load_state_dict(model_state, strict=False)
        print(f"  Stage 1 loaded from: {path}")

        for param in self.stage1.parameters():
            param.requires_grad = False
        self.stage1.eval()

        n_frozen = sum(p.numel() for p in self.stage1.parameters())
        n_trainable = sum(p.numel() for p in self.stage3.parameters())
        print(f"  Stage 1: {n_frozen:,} params (frozen)")
        print(f"  Stage 3: {n_trainable:,} params (trainable)")
        self._stage1_loaded = True

    def forward(self, source, class_idx):
        """
        Sequential forward: Stage 1 -> Stage 2 -> Stage 3.

        Args:
            source: (B, N, 3) preprocessed input point cloud
            class_idx: (B,) tooth class indices (0-6)

        Returns:
            Dict with aligned, rotation, translation, transform, rotation_matrix,
            plus stage1_aligned, stage2_aligned for debugging.
        """
        B = source.shape[0]
        device = source.device

        # Stage 1: PointNet coarse alignment (frozen, no grad)
        self.stage1.eval()
        with torch.no_grad():
            s1_result = self.stage1(source, class_idx)
            T_stage1 = s1_result['transform']
            source_s1 = s1_result['aligned']

        # Stage 2: PCA-ICP refinement (parallel across batch, no grad)
        # ICP is CPU-bound; Open3D releases GIL → threads give real parallelism
        source_s1_np = source_s1.detach().cpu().numpy()
        pair_classes = [_IDX_TO_PAIR_CLASS.get(class_idx[i].item(), 'U1') for i in range(B)]

        def _run_icppca(args):
            pts, pc = args
            return self.stage2_icppca.compute_transform(pts, target=None, pair_class=pc)

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(B, 8)) as pool:
            T_stage2_np = list(pool.map(_run_icppca, zip(source_s1_np, pair_classes)))

        T_stage2 = torch.stack([torch.from_numpy(T).float() for T in T_stage2_np], dim=0).to(device)
        source_s2 = apply_transform_4x4(source_s1, T_stage2)

        # Stage 3: PointNet residual correction (trainable)
        s3_result = self.stage3(source_s2.detach(), class_idx)

        # Combined transform: T_stage3 @ T_stage2 @ T_stage1
        T_stage3 = s3_result['transform']
        T_combined = torch.bmm(T_stage3, torch.bmm(T_stage2, T_stage1))

        return {
            'aligned': s3_result['aligned'],
            'rotation': s3_result['rotation'],
            'translation': s3_result['translation'],
            'transform': T_combined,
            'rotation_matrix': T_combined[:, :3, :3],
            'stage1_aligned': source_s1,
            'stage2_aligned': source_s2,
        }
