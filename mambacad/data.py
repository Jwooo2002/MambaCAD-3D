import numpy as np
import torch

from .protocol import PATCH_SHAPE


def load_patches(path):
    array = np.load(path, allow_pickle=False)
    if (array.ndim != 4 or array.shape[1:] != PATCH_SHAPE or len(array) == 0
            or array.dtype != np.float32 or not np.isfinite(array).all()):
        raise ValueError(f"Expected finite float32 HU patches [N, 64, 32, 32] in {path}")
    array = (np.clip(array, -300, 400) + 300) / 700
    return torch.from_numpy(np.ascontiguousarray(array)).unsqueeze(1)
