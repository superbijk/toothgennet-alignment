"""
PCA-ICP w/ PointNet + PointNet Refinement — clean sequential forward.

All 3 stages run in forward() every step. No caching.
Stage 1 (frozen PointNet) and Stage 2 (PCA snap + ICP) run with no_grad.
Only Stage 3 (PointNet refinement) receives gradients.

Pipeline per step:
  random 2048 pts -> Stage 1 PointNet -> Stage 2 PCA snap+ICP -> Stage 3 PointNet -> aligned
"""

from typing import Dict
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor

from alignment.models.config import DEFAULT_GLOBAL_SCALE
from .icppca import ICPPCAAlignment
from .pointnet import AlignmentPointNet
from .base import AlignmentModelBase
from .utils import apply_transform_4x4


_PAIR_CLASS_TO_IDX = {f'U{i+1}': i for i in range(7)}
_IDX_TO_PAIR_CLASS = {v: k for k, v in _PAIR_CLASS_TO_IDX.items()}


class PointNetPCAICPRefine(AlignmentModelBase):
    """Clean sequential: PointNet -> PCA snap -> ICP -> PointNet refine."""

    model_name = "pcaicp_pointnet_refine"
    is_classical = False

    def __init__(
        self,
        feature_dim=1024,
        dropout=0.3,
        use_6d_rotation=True,
        num_classes=7,
        class_embedding_dim=64,
        global_scale=DEFAULT_GLOBAL_SCALE,
        templates=None,
        stage1_checkpoint=None,
    ):
        super().__init__(use_6d_rotation=use_6d_rotation)

        # Stage 1: frozen PointNet
        self.stage1 = AlignmentPointNet(
            feature_dim=feature_dim, dropout=0.0,
            use_6d_rotation=use_6d_rotation,
            num_classes=num_classes,
            class_embedding_dim=class_embedding_dim,
        )

        # Stage 2: PCA snap + ICP
        self.icppca = ICPPCAAlignment(
            global_scale=global_scale, templates=templates,
        )
        self.templates = templates or {}

        # Stage 3: trainable PointNet refinement
        self.stage3 = AlignmentPointNet(
            feature_dim=feature_dim, dropout=dropout,
            use_6d_rotation=use_6d_rotation,
            num_classes=num_classes,
            class_embedding_dim=class_embedding_dim,
        )

        self._stage1_checkpoint = stage1_checkpoint
        self._stage1_loaded = False

    def load_stage1(self, checkpoint_path=None):
        """Load and freeze Stage 1 ONLY. Does NOT touch Stage 3."""
        path = checkpoint_path or self._stage1_checkpoint
        if not path:
            return
        state = torch.load(path, map_location='cpu')
        model_state = state.get('model_state_dict', state)
        self.stage1.load_state_dict(model_state, strict=False)
        for p in self.stage1.parameters():
            p.requires_grad = False
        self.stage1.eval()
        n1 = sum(p.numel() for p in self.stage1.parameters())
        print(f"  Stage 1: {n1:,} params (frozen)")
        self._stage1_loaded = True

    def init_stage3_from_pointnet(self, checkpoint_path=None):
        """Transfer learning: init Stage 3 from pre-trained PointNet.
        Call ONCE before new training, NOT at inference or resume."""
        path = checkpoint_path or self._stage1_checkpoint
        if not path:
            return
        state = torch.load(path, map_location='cpu')
        model_state = state.get('model_state_dict', state)
        self.stage3.load_state_dict(model_state, strict=False)
        n3 = sum(p.numel() for p in self.stage3.parameters())
        print(f"  Stage 3: {n3:,} params (initialized from PointNet, trainable)")

    def forward(self, source, class_idx):
        """
        Clean sequential: Stage 1 -> Stage 2 -> Stage 3, every step.

        Args:
            source: (B, N, 3) input points
            class_idx: (B,) tooth class indices
        """
        B = source.shape[0]
        device = source.device

        # Stage 1: PointNet coarse (frozen)
        self.stage1.eval()
        with torch.no_grad():
            s1 = self.stage1(source, class_idx)
            T_s1 = s1['transform']
            source_s1 = s1['aligned']

        # Stage 2: PCA snap to identity + ICP (parallel on CPU)
        s1_np = source_s1.detach().cpu().numpy()
        pair_classes = [_IDX_TO_PAIR_CLASS.get(class_idx[i].item(), 'U1') for i in range(B)]

        def _run_snap_icp(args):
            pts, pc = args
            return self.icppca.compute_transform_with_proposal(
                pts, pc, np.eye(3, dtype=np.float32)
            )

        with ThreadPoolExecutor(max_workers=min(B, 8)) as pool:
            T_s2_list = list(pool.map(_run_snap_icp, zip(s1_np, pair_classes)))

        T_s2 = torch.stack([torch.from_numpy(T).float() for T in T_s2_list], dim=0).to(device)
        source_s2 = apply_transform_4x4(source_s1, T_s2)

        # Stage 3: PointNet refinement (trainable, detach from Stage 1+2)
        s3 = self.stage3(source_s2.detach(), class_idx)

        # Combined transform
        T_s3 = s3['transform']
        T_combined = torch.bmm(T_s3, torch.bmm(T_s2, T_s1))

        T_stage12 = torch.bmm(T_s2, T_s1)

        return {
            'aligned': s3['aligned'],
            'rotation': s3['rotation'],
            'translation': s3['translation'],
            'transform': T_combined,
            'transform_stage3': T_s3,         # Stage 3 residual only
            'transform_stage12': T_stage12,   # Stage 1+2 combined (for T_gt computation)
            'rotation_matrix': T_combined[:, :3, :3],
        }
