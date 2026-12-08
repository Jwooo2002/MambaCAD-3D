"""Center-weighted reconstruction error normalized by the peripheral error."""

import numpy as np
import torch

from .protocol import TRAINING


def radial_maps(device):
    mm = (np.arange(32) + 0.5 - 16) * 0.25
    radius_squared = np.add.outer(mm**2, mm**2)
    weights = 0.25 + 0.75 * np.exp(-radius_squared / 8.0)
    return (torch.as_tensor(weights / weights.mean(), device=device),
            torch.as_tensor(radius_squared >= 9.0, device=device))


def patch_scores(residual, weights, periphery):
    center = (residual * weights).flatten(1).sum(1)
    outside = residual[..., periphery].flatten(1).mean(1)
    ratio = center / (outside + 1e-12).double()
    return torch.stack((center, outside, ratio), dim=-1).cpu().tolist()


def top5_mean(ratios):
    values = np.asarray(ratios, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Each patient must have finite patch scores")
    return float(np.sort(values)[-5:].mean())


@torch.inference_mode()
def score_case(model, patches, device, maps):
    scores = []
    for x in patches.split(TRAINING["batch_size"]):
        x = x.to(device)
        recon, _ = model(x)
        scores.extend(patch_scores((x - recon).square(), *maps))
    return scores
