"""Patient partitions and portable paths used by preprocessing, training and evaluation."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAINING = json.loads((ROOT / "protocol/training.json").read_text())
SEEDS = tuple(TRAINING["seeds"])
PATCH_SHAPE = (64, 32, 32)


def patch_path(root, case):
    return Path(root) / "asoca" / "depth_64" / f"{case}.npy"


def partition(fold):
    study = json.loads((ROOT / "protocol/asoca.json").read_text())
    splits = {row["fold"]: row for row in study["folds"]}
    if fold not in splits:
        raise ValueError("ASOCA folds are numbered 1 through 4")
    split = splits[fold]
    ids = split["train"] + split["test"]
    labels = {case: int(case.startswith("Diseased_")) for case in ids}
    if len(ids) != len(set(ids)) or any(labels[case] != 0 for case in split["train"]):
        raise ValueError("Overlapping partitions or a positive case in normal-only training")
    return split, labels
