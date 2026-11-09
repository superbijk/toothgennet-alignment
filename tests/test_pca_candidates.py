"""Regression tests: PCA pre-alignment returns proper rotations only (det +1).

``pca_prealign`` built its candidates from all eight sign patterns of the principal axes,
R = Vt^T diag(s) Vs. Four of the eight are reflections (det -1), and PCA kept the minimum-Chamfer
candidate among all eight, so a near-symmetric tooth could come back as its mirror image. gPCA ranked
the candidates by arccos((trace - 1) / 2), a formula valid only for rotations. The candidates are now
the four sign patterns whose R has det +1, also when an SVD basis is itself a reflection.

Run from the repository root:  python -m pytest tests
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alignment.utils.registration import pca_prealign  # noqa: E402

MIRROR_X = np.diag([-1.0, 1.0, 1.0])


def _cloud(n=400, seed=0):
    """Small anisotropic, asymmetric cloud: distinct principal variances and a skewed X axis."""
    rng = np.random.default_rng(seed)
    pts = rng.normal(size=(n, 3)) * np.array([3.0, 1.5, 0.6])
    pts[:, 0] += 0.4 * pts[:, 1] ** 2      # bend along X so the cloud is not mirror-symmetric
    return pts.astype(np.float32)


def _assert_rotation(R, tol=1e-4):
    R = np.asarray(R, dtype=np.float64)
    assert np.allclose(R.T @ R, np.eye(3), atol=tol), "not orthogonal"
    assert np.linalg.det(R) == pytest.approx(1.0, abs=tol), f"det = {np.linalg.det(R):+.6f}, not +1"


@pytest.mark.parametrize("mirrored", [False, True])
def test_all_candidates_are_rotations(mirrored):
    target = _cloud()
    R_true = Rotation.from_euler("xyz", [30, -50, 110], degrees=True).as_matrix()
    source = target @ R_true.T
    if mirrored:                            # source is the mirror image of a rotated target
        source = source @ MIRROR_X
    cands = pca_prealign(source, target, return_all_candidates=True)
    assert len(cands) == 4
    for c in cands:
        _assert_rotation(c["R"])
        _assert_rotation(c["T"][:3, :3])
    # four distinct candidates: the identity and the three half-turns about the template axes
    Rs = [np.asarray(c["R"], dtype=np.float64) for c in cands]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not np.allclose(Rs[i], Rs[j], atol=1e-3)


@pytest.mark.parametrize("mirrored", [False, True])
def test_chosen_candidate_is_a_rotation(mirrored):
    target = _cloud(seed=1)
    R_true = Rotation.from_euler("zyx", [75, 20, -140], degrees=True).as_matrix()
    source = target @ R_true.T
    if mirrored:
        source = source @ MIRROR_X
    res = pca_prealign(source, target, return_transform=True)
    _assert_rotation(res.rotation)
    _assert_rotation(res.transformation[:3, :3])
    if not mirrored:                        # a rotated copy is recovered exactly (up to float error)
        assert np.allclose(res.rotation, R_true.T, atol=1e-3)


@pytest.mark.parametrize("flip_source,flip_target", [(False, False), (True, False), (False, True), (True, True)])
def test_reflected_svd_basis(monkeypatch, flip_source, flip_target):
    """An SVD basis with det -1 still yields four proper candidates (the sign rule uses det Vs det Vt).

    The signs LAPACK gives the singular vectors are arbitrary, so the test forces each parity: it flips
    the third right-singular vector of the source and/or the target basis, which flips that det."""
    real_svd = np.linalg.svd
    seen = []

    def svd_with_flip(a, full_matrices=True, **kw):
        U, S, Vt = real_svd(a, full_matrices=full_matrices, **kw)
        if (flip_source, flip_target)[len(seen) % 2]:
            U, Vt = U.copy(), Vt.copy()
            U[:, 2] *= -1
            Vt[2] *= -1
        seen.append(np.sign(np.linalg.det(Vt)))
        return U, S, Vt

    monkeypatch.setattr(np.linalg, "svd", svd_with_flip)
    target = _cloud(seed=2)
    R_true = Rotation.from_euler("xyz", [-20, 35, 160], degrees=True).as_matrix()
    for source in (target @ R_true.T, (target @ R_true.T) @ MIRROR_X):
        cands = pca_prealign(source, target, return_all_candidates=True)
        assert len(cands) == 4
        for c in cands:
            _assert_rotation(c["R"])
        _assert_rotation(pca_prealign(source, target, return_transform=True).rotation)
    monkeypatch.undo()
    assert len(seen) == 8 and set(seen) <= {-1.0, 1.0}


def test_gpca_snap_returns_a_rotation():
    """gPCA's geodesic snap (ICPPCAAlignment.compute_transform_with_proposal) picks a proper rotation,
    even when the PointNet proposal itself lies nearest the mirror image."""
    from alignment.models.networks.icppca import ICPPCAAlignment
    target = _cloud(n=600, seed=3) * 0.05  # normalised units, like the preprocessed teeth
    R_true = Rotation.from_euler("xyz", [10, 80, -35], degrees=True).as_matrix()
    source = (target @ R_true.T) @ MIRROR_X
    model = ICPPCAAlignment(templates={"U1": target})
    for proposal in (np.eye(3), MIRROR_X @ R_true.T, R_true.T):
        T = model.compute_transform_with_proposal(source, "U1", proposal.astype(np.float32))
        _assert_rotation(T[:3, :3], tol=1e-3)
    T = model.compute_transform(source, target, "U1")
    _assert_rotation(T[:3, :3], tol=1e-3)
