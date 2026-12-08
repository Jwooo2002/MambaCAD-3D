"""Read ASOCA root-to-tip polylines and construct vessel-normal frames in LPS mm."""

import numpy as np


def _points(points):
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError('Points must be finite [N,3] physical coordinates')
    return p


def ordered_paths(points, lines):
    """Merge identical ordered prefixes and return leaves in source insertion order."""
    coordinates, parents, has_child = [], [], []
    nodes = {}
    for line in lines:
        parent = -1
        previous = None
        seen = set()
        for point_id in line:
            if not 0 <= point_id < len(points):
                raise ValueError("Centerline point index is out of bounds")
            position = tuple(points[point_id])
            if position == previous:
                continue
            if position in seen:
                raise ValueError("Centerline revisits a coordinate")
            seen.add(position)
            key = (parent, position)
            if key not in nodes:
                nodes[key] = len(parents)
                parents.append(parent)
                coordinates.append(points[point_id])
                has_child.append(False)
                if parent >= 0:
                    if np.linalg.norm(points[point_id] - coordinates[parent]) <= 1e-10:
                        raise ValueError("Centerline contains a zero-length edge")
                    has_child[parent] = True
            parent = nodes[key]
            previous = position

    coordinates = np.asarray(coordinates)
    paths = []
    for leaf, branched in enumerate(has_child):
        if branched:
            continue
        if parents[leaf] == -1:
            raise ValueError("Centerline root is isolated")
        indices = []
        node = leaf
        while node != -1:
            indices.append(node)
            node = parents[node]
        paths.append(coordinates[indices[::-1]])
    if not paths:
        raise ValueError("No root-to-tip centerlines")
    return coordinates, paths


def read_centerlines(path, origin, direction):
    """Read the supplied VTP cells and apply the ASOCA origin convention."""
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    if not path.is_file():
        raise FileNotFoundError(path)
    if not np.allclose(np.asarray(direction).reshape(3, 3), np.eye(3), atol=1e-6):
        raise ValueError("ASOCA centerlines require identity image direction")
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    poly = reader.GetOutput()
    if poly.GetNumberOfPoints() == 0:
        raise ValueError(f"Empty centerline file {path}")
    points = _points(vtk_to_numpy(poly.GetPoints().GetData())).copy()
    points[:, :2] += 2 * np.asarray(origin)[:2]
    cells = poly.GetLines()
    cells.InitTraversal()
    ids = vtk.vtkIdList()
    lines = []
    while cells.GetNextCell(ids):
        if ids.GetNumberOfIds() >= 2:
            lines.append([ids.GetId(i) for i in range(ids.GetNumberOfIds())])
    return ordered_paths(points, lines)


def resample_path(points, spacing_mm=0.5):
    """Interpolate equal arc-length steps up to the last complete interval."""
    p = _points(points)
    if not np.isfinite(spacing_mm) or spacing_mm <= 0:
        raise ValueError('spacing_mm must be finite and positive')
    if len(p) < 2:
        raise ValueError('At least two distinct centerline points are required')
    p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-10]]
    if len(p) < 2:
        raise ValueError('Zero-length centerline')
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    count = int(np.floor(arc[-1] / spacing_mm + 1e-10))
    distances = np.arange(count + 1, dtype=float) * spacing_mm
    distances = distances[distances <= arc[-1] + 1e-9]
    return np.column_stack([np.interp(distances, arc, p[:, axis]) for axis in range(3)])


def parallel_transport_frames(points):
    """Return tangent, u, v [N,3] orthonormal frames in physical coordinates.

    Minimal-rotation transport avoids arbitrary axis switching and preserves the
    true tangent instead of clamping it. Exact tangent reversal is ambiguous and
    raises for source review. End tangents are one-sided; interior tangents bisect
    adjacent unit segment directions.
    """
    p = _points(points)
    if len(p) < 2:
        raise ValueError('At least two points required for frames')
    segments = np.diff(p, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    if np.any(lengths < 1e-10):
        raise ValueError('Consecutive duplicate samples have undefined tangents')
    segments /= lengths[:, None]
    tangent = np.vstack((segments[0], segments[:-1] + segments[1:], segments[-1]))
    norm = np.linalg.norm(tangent, axis=1)
    if np.any(norm < 1e-8):
        raise ValueError('180-degree centerline reversal has undefined frame')
    tangent /= norm[:, None]
    u, v = np.empty_like(tangent), np.empty_like(tangent)
    seed = np.eye(3)[np.argmin(np.abs(tangent[0]))]
    u[0] = seed - np.dot(seed, tangent[0]) * tangent[0]
    u[0] /= np.linalg.norm(u[0])
    for i in range(1, len(p)):
        a, b = tangent[i - 1], tangent[i]
        axis = np.cross(a, b)
        cosine = float(np.clip(np.dot(a, b), -1, 1))
        if cosine < -1 + 1e-8:
            raise ValueError('180-degree tangent reversal requires review')
        # Rodrigues rotation with non-unit cross product, stable near zero angle.
        rotated = u[i - 1] + np.cross(axis, u[i - 1]) + np.cross(axis, np.cross(axis, u[i - 1])) / (1 + cosine)
        u[i] = rotated - np.dot(rotated, b) * b
        u[i] /= np.linalg.norm(u[i])
    v[:] = np.cross(tangent, u)
    return tangent, u, v
