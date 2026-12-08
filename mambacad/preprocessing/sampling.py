"""Resample a CCTA in millimetres on planes perpendicular to each vessel path."""

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter

from ..protocol import PATCH_SHAPE
from .centerlines import parallel_transport_frames, resample_path


def physical_to_indices(points, origin, spacing, direction):
    inverse = np.linalg.inv(np.asarray(direction).reshape(3, 3))
    return ((points - np.asarray(origin)) @ inverse.T) / np.asarray(spacing)


def window_starts(count):
    depth = PATCH_SHAPE[0]
    if count <= depth:
        return [0]
    starts = list(range(0, count - depth + 1, depth // 2))
    if starts[-1] != count - depth:
        starts.append(count - depth)
    return starts


def cubic_patches(volume, paths, origin, spacing, direction):
    depth = PATCH_SHAPE[0]
    coefficients = spline_filter(np.clip(volume, -300, 400), order=3, mode="constant")
    offset = (np.arange(32) + 0.5 - 16) * 0.25
    xx, yy = np.meshgrid(offset, offset, indexing="xy")
    patches, seen = [], set()
    for path in paths:
        centers = resample_path(path, spacing_mm=0.5)
        if len(centers) < 2:
            continue
        _, u, v = parallel_transport_frames(centers)
        planes = np.empty((len(centers), 32, 32), dtype=np.float32)
        for first in range(0, len(centers), 128):
            section = slice(first, first + 128)
            grid = (centers[section, None, None, :]
                    + xx[None, :, :, None] * u[section, None, None, :]
                    + yy[None, :, :, None] * v[section, None, None, :])
            xyz = physical_to_indices(grid, origin, spacing, direction)
            planes[section] = map_coordinates(
                coefficients, np.moveaxis(xyz[..., ::-1], -1, 0), output=np.float32,
                order=3, mode="constant", cval=-300.0, prefilter=False,
            )
        np.clip(planes, -300, 400, out=planes)
        geometry = np.column_stack((centers, u, v))
        for start in window_starts(len(planes)):
            stop = min(start + depth, len(planes))
            key = np.round(geometry[start:stop], 5).astype("<f8").tobytes()
            if key in seen:
                continue
            seen.add(key)
            patch = planes[start:stop]
            patches.append(np.pad(patch, ((0, depth - len(patch)), (0, 0), (0, 0)), mode="edge"))
    if not patches:
        raise ValueError("No centerline path produced a patch")
    result = np.stack(patches)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite interpolated HU")
    return result
