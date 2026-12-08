"""ASOCA training settings and patient splits used for the reported results."""

from pathlib import Path

PATCH_SHAPE = (64, 32, 32)
TRAINING = {
    "seeds": [42, 123, 2024],
    "epochs": 100,
    "batch_size": 2,
    "learning_rate": 1e-4,
    "min_learning_rate": 1e-6,
    "weight_decay": 0.0,
    "entropy_weight": 2e-5,
    "clip_grad_norm": 1.0,
    "shuffle_seed_offset": 1000003,
}
SEEDS = tuple(TRAINING["seeds"])

# The original loading order determines which patches appear in each shuffled batch.
CASE_ORDER = (10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 1, 20, 2, 3, 4, 5, 6, 7, 8, 9)
HELD_OUT_NORMALS = {
    1: (10, 11, 18, 5, 7),
    2: (13, 15, 20, 6, 8),
    3: (12, 14, 19, 3, 9),
    4: (16, 17, 1, 2, 4),
}


def patch_path(root, case):
    return Path(root) / "asoca" / "depth_64" / f"{case}.npy"


def partition(fold):
    if fold not in HELD_OUT_NORMALS:
        raise ValueError("ASOCA folds are numbered 1 through 4")
    held_out = HELD_OUT_NORMALS[fold]
    train = [f"Normal_{i}" for i in CASE_ORDER if i not in held_out]
    test = [f"Normal_{i}" for i in held_out] + [f"Diseased_{i}" for i in CASE_ORDER]
    labels = {case: int(case.startswith("Diseased_")) for case in train + test}
    return {"fold": fold, "train": train, "test": test}, labels
