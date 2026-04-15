#!/usr/bin/env python3
"""Compute dataset composition counts for Table 1 of the manuscript.

Walks the canonicalized training HDF5 and the FDI16 HDF5, counts samples per
pair class (U1-U7), reproduces the deterministic stratified train/val split
that the training pipeline uses, and writes the result to a CSV that build.py
loads when assembling Table 1.

Replaces the hand-typed ``t1_train`` literal that previously lived inside
``build.py:generate_tables_xlsx``.

Output: ``instance/analysis/model_alignment/data/dataset_composition.csv``
Columns: ``dataset, pair_class, fdi_numbers, n_train, n_val, n_total``

Run:
    python alignment/scripts/manuscript/compute_dataset_composition.py
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import h5py

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from alignment.config_loader import cfg  # noqa: E402
from alignment.models.training.dataset import create_stratified_split  # noqa: E402

OUTPUT_CSV = (
    PROJECT_ROOT
    / "instance"
    / "analysis"
    / "model_alignment"
    / "data"
    / "dataset_composition.csv"
)

PAIR_CLASS_ORDER = ["U1", "U2", "U3", "U4", "U5", "U6", "U7"]
FDI_TO_PAIR = {
    "11": "U1", "21": "U1",
    "12": "U2", "22": "U2",
    "13": "U3", "23": "U3",
    "14": "U4", "24": "U4",
    "15": "U5", "25": "U5",
    "16": "U6", "26": "U6",
    "17": "U7", "27": "U7",
}
PAIR_TO_FDI = {
    "U1": "11, 21",
    "U2": "12, 22",
    "U3": "13, 23",
    "U4": "14, 24",
    "U5": "15, 25",
    "U6": "16, 26",
    "U7": "17, 27",
}


def compute_training_counts() -> list[dict]:
    """Walk the canonicalized training HDF5 and count train/val per pair class.

    Uses the same stratified split create_stratified_split() produces, so the
    counts here exactly match what the training run sees.
    """
    hdf5_path = cfg.project.datasets.training
    train_ids, val_ids, _ = create_stratified_split(str(hdf5_path), train_percent=1.0, val_ratio=0.2, seed=42)

    train_set = set(train_ids)
    val_set = set(val_ids)

    pair_train: dict[str, int] = defaultdict(int)
    pair_val: dict[str, int] = defaultdict(int)
    pair_total: dict[str, int] = defaultdict(int)

    with h5py.File(str(hdf5_path), "r") as f:
        for sid in f.keys():
            if not sid.isdigit():
                continue
            tooth_class = f[sid].attrs["tooth_class"]
            pair = FDI_TO_PAIR.get(str(tooth_class))
            if pair is None:
                continue
            pair_total[pair] += 1
            if sid in train_set:
                pair_train[pair] += 1
            elif sid in val_set:
                pair_val[pair] += 1

    rows = []
    for pair in PAIR_CLASS_ORDER:
        rows.append({
            "dataset": "training",
            "pair_class": pair,
            "fdi_numbers": PAIR_TO_FDI[pair],
            "n_train": pair_train[pair],
            "n_val": pair_val[pair],
            "n_total": pair_total[pair],
        })
    rows.append({
        "dataset": "training",
        "pair_class": "Total",
        "fdi_numbers": "",
        "n_train": sum(pair_train.values()),
        "n_val": sum(pair_val.values()),
        "n_total": sum(pair_total.values()),
    })
    return rows


def compute_fdi16_counts() -> list[dict]:
    """Walk the FDI16 HDF5 and count the U6 first molars."""
    hdf5_path = cfg.project.datasets.fdi16
    n_samples = 0
    with h5py.File(str(hdf5_path), "r") as f:
        for key in f.keys():
            attrs = dict(f[key].attrs)
            if attrs.get("pair_class") == "U6":
                n_samples += 1

    return [{
        "dataset": "fdi16",
        "pair_class": "U6",
        "fdi_numbers": "16",
        "n_train": "",
        "n_val": n_samples,
        "n_total": n_samples,
    }]


def main():
    print(f"Computing dataset composition...")
    rows = compute_training_counts() + compute_fdi16_counts()

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["dataset", "pair_class", "fdi_numbers", "n_train", "n_val", "n_total"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"  Wrote {len(rows)} rows to {OUTPUT_CSV}")
    for row in rows:
        print(f"    {row['dataset']:8s}  {row['pair_class']:6s}  {row['n_train']:>5}  {row['n_val']:>5}  {row['n_total']:>5}")


if __name__ == "__main__":
    main()
