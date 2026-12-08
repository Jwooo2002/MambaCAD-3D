import unittest

import numpy as np

from mambacad.preprocessing.centerlines import ordered_paths
from mambacad.preprocessing.sampling import cubic_patches, physical_to_indices, window_starts


class GeometryTests(unittest.TestCase):
    def test_physical_coordinates(self):
        direction = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        origin = np.array([15, 27, -2])
        spacing = np.array([0.4, 0.6, 1.0])
        voxel = np.array([[3.5, 7.2, 4.25]])
        physical = (voxel * spacing) @ direction.T + origin
        np.testing.assert_allclose(physical_to_indices(physical, origin, spacing, direction), voxel)

    def test_shared_prefix_and_distinct_paths_at_crossings(self):
        points = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 1, 1]])
        _, paths = ordered_paths(points, [[0, 1, 2], [0, 1], [0, 1, 3, 2], [0, 1, 2]])
        self.assertEqual(len(paths), 2)
        np.testing.assert_array_equal(paths[0], points[[0, 1, 2]])
        np.testing.assert_array_equal(paths[1], points[[0, 1, 3, 2]])

    def test_padding_and_duplicate_windows(self):
        # A synthetic CT with a linear intensity gradient along its longitudinal axis.
        image = np.broadcast_to(np.arange(32, dtype=np.float32)[:, None, None], (32, 32, 32)).copy()
        path = np.array([[16, 16, 12], [16, 16, 18]], dtype=float)
        result = cubic_patches(image, [path, path], (0, 0, 0), (1, 1, 1), np.eye(3))
        self.assertEqual(result.shape, (1, 64, 32, 32))
        np.testing.assert_allclose(result[0, :13, 16, 16], np.arange(12, 18.1, .5), atol=1e-5)
        np.testing.assert_array_equal(result[0, 12], result[0, -1])
        self.assertEqual(window_starts(98), [0, 32, 34])


if __name__ == "__main__":
    unittest.main()
