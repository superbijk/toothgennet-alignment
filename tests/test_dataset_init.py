"""Regression tests: PairedAlignmentDataset keeps its state on the instance.

A stray ``@classmethod`` above ``PairedAlignmentDataset.__init__`` (introduced in e64c652) made ``__init__``
receive the class, so every attribute was written onto the class and shared by all instances:
building the val dataset switched the train dataset's augmentation off, in the ``use_icp_prealign`` path the
train dataset took the val ``sample_ids``, and spawn-started DataLoader workers (Windows) crashed with
``AttributeError: ... no attribute 'sample_ids'``.

Run from the repository root:  python -m pytest tests
"""
import pickle
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alignment.models.training.dataset import (  # noqa: E402
    PairedAlignmentDataset,
    create_stratified_dataloaders,
    create_stratified_split,
)

INSTANCE_ATTRS = (
    "hdf5_path", "n_points", "global_scale", "augment", "augment_rotation_range",
    "augment_translation_range", "transforms_path", "sample_ids",
    "_transforms", "_use_transforms", "_templates",
)
N_POINTS = 16


@pytest.fixture
def tiny_hdf5(tmp_path):
    """20 samples, two FDI classes (11 right, 21 left), with every field __getitem__ reads."""
    path = tmp_path / "tiny_training_dataset.hdf5"
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        for i in range(20):
            g = f.create_group(str(i))
            g.create_dataset("source_points", data=rng.normal(size=(64, 3)).astype(np.float32))
            g.create_dataset("target_points", data=rng.normal(size=(64, 3)).astype(np.float32))
            g.create_dataset("transformation_matrix", data=np.eye(4))
            g.attrs["tooth_class"] = "11" if i % 2 == 0 else "21"
            g.attrs["person_stem"] = f"P{i:03d}_upper"
    return path


@pytest.fixture
def split(tiny_hdf5):
    train_ids, val_ids, _ = create_stratified_split(str(tiny_hdf5), 1.0, 0.2, 42)
    assert train_ids and val_ids and not set(train_ids) & set(val_ids)
    return train_ids, val_ids


def _is_identity(rotations):
    return torch.allclose(rotations, torch.eye(3).expand_as(rotations))


def test_init_is_a_plain_instance_method():
    assert not isinstance(PairedAlignmentDataset.__dict__["__init__"], classmethod)


def test_train_and_val_keep_their_own_state(tiny_hdf5, split):
    train_ids, val_ids = split
    train = PairedAlignmentDataset(tiny_hdf5, n_points=N_POINTS, augment=True, sample_ids=train_ids)
    val = PairedAlignmentDataset(tiny_hdf5, n_points=N_POINTS, augment=False, sample_ids=val_ids)

    for attr in INSTANCE_ATTRS:
        assert attr in vars(train), f"{attr} not stored on the train instance"
        assert attr in vars(val), f"{attr} not stored on the val instance"
        assert attr not in vars(PairedAlignmentDataset), f"{attr} leaked onto the class"
    assert not hasattr(PairedAlignmentDataset, "sample_ids")

    assert train.augment is True and val.augment is False
    assert train.sample_ids == train_ids and val.sample_ids == val_ids
    assert len(train) == len(train_ids) and len(val) == len(val_ids)

    # The flags take effect in __getitem__: train draws a rotation, val returns the identity.
    np.random.seed(0)
    train_rot = torch.stack([train[i]["aug_rotation"] for i in range(len(train))])
    val_rot = torch.stack([val[i]["aug_rotation"] for i in range(len(val))])
    assert not _is_identity(train_rot)
    assert _is_identity(val_rot)
    assert train[0]["sample_id"] == train_ids[0] and val[0]["sample_id"] == val_ids[0]


def test_state_survives_pickling(tiny_hdf5, split):
    """Spawn-started DataLoader workers receive the dataset by pickle; its state must travel with it."""
    train_ids, _ = split
    train = PairedAlignmentDataset(tiny_hdf5, n_points=N_POINTS, augment=True, sample_ids=train_ids)
    clone = pickle.loads(pickle.dumps(train))
    assert vars(clone)["sample_ids"] == train_ids
    assert vars(clone)["augment"] is True


@pytest.mark.parametrize("use_icp_prealign", [False, True])
def test_dataloaders_iterate_the_right_split(tiny_hdf5, split, tmp_path, use_icp_prealign):
    train_ids, val_ids = split
    kwargs = {}
    if use_icp_prealign:
        cache = tmp_path / "transforms.pkl"
        with open(cache, "wb") as fh:
            pickle.dump({sid: np.eye(4) for sid in train_ids + val_ids}, fh)
        kwargs = dict(use_icp_prealign=True, transform_cache_path=cache)
    train_loader, val_loader, info = create_stratified_dataloaders(
        str(tiny_hdf5), batch_size=4, n_points=N_POINTS, num_workers=0, seed=42, **kwargs)
    train_ds, val_ds = train_loader.dataset, val_loader.dataset

    iterated_train = {train_ds.sample_ids[i] for i in train_loader.sampler.indices}
    iterated_val = {val_ds.sample_ids[i] for i in val_loader.sampler.indices}
    assert iterated_train == set(train_ids)
    assert iterated_val == set(val_ids)
    assert info["steps_per_epoch"] == len(train_loader) == -(-len(train_ids) // 4)
    # Standard path: training is augmented and validation is not. Pre-aligned path: neither is.
    assert train_ds.augment is (not use_icp_prealign)
    assert val_ds.augment is False


def test_spawn_worker_reads_the_dataset(tiny_hdf5, split):
    """The Windows failure mode, on any OS: a spawn-started worker must see sample_ids."""
    train_ids, _ = split
    train = PairedAlignmentDataset(tiny_hdf5, n_points=N_POINTS, augment=True, sample_ids=train_ids)
    loader = torch.utils.data.DataLoader(train, batch_size=4, num_workers=1, multiprocessing_context="spawn")
    batch = next(iter(loader))
    assert list(batch["sample_id"]) == train_ids[:4]
