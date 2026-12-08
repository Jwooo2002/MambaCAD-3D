"""Token orders and their inverse merges on each encoder feature grid."""

from functools import lru_cache

import torch


@lru_cache(maxsize=64)
def spiral_order(depth, height, width, device):
    """Start in the center on slice zero, reverse the spiral on each successive slice."""
    ring = []
    top, bottom, left, right = 0, height - 1, 0, width - 1
    while top <= bottom and left <= right:
        ring.extend(top * width + col for col in range(left, right + 1))
        top += 1
        ring.extend(row * width + right for row in range(top, bottom + 1))
        right -= 1
        if top <= bottom:
            ring.extend(bottom * width + col for col in range(right, left - 1, -1))
            bottom -= 1
        if left <= right:
            ring.extend(row * width + left for row in range(bottom, top - 1, -1))
            left += 1
    outer = torch.tensor(ring, device=device)
    inner = outer.flip((0,))
    order = torch.cat([(inner if z % 2 == 0 else outer) + z * height * width
                       for z in range(depth)])
    return order, torch.argsort(order)


def corospiral(x):
    order, _ = spiral_order(*x.shape[-3:], x.device)
    forward = x.flatten(2).index_select(2, order)
    return torch.stack((forward, forward.flip((-1,))), dim=1)


def merge_corospiral(y, shape):
    _, inverse = spiral_order(*shape[-3:], y.device)
    return (y[:, 0] + y[:, 1].flip((-1,))).index_select(2, inverse).reshape(shape)
