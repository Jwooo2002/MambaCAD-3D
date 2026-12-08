"""Data-free checks for the study's model, scoring and patient partitions."""

import csv
import unittest
from statistics import mean

import numpy as np
import torch

from mambacad import scans
from mambacad.model import MambaCAD
from mambacad.protocol import ROOT, SEEDS, partition
from mambacad.scoring import patch_scores, radial_maps, top5_mean


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_model_and_gradients(self):
        torch.manual_seed(42)
        model = MambaCAD()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 1720121)
        x = torch.rand(1, 1, 8, 4, 4)
        recon, attention = model(x)
        self.assertEqual(recon.shape, x.shape)
        self.assertEqual(attention.shape, (1, 2, 300))
        torch.testing.assert_close(attention.sum(-1), torch.ones_like(attention[..., 0]))
        (recon - x).square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_corospiral_order_and_inverse(self):
        x = torch.arange(8 * 4 * 4).reshape(1, 1, 8, 4, 4).float()
        y = scans.corospiral(x)
        torch.testing.assert_close(y[:, 0].sort().values, x.flatten(2))
        torch.testing.assert_close(y[:, 0], y[:, 1].flip((-1,)))
        torch.testing.assert_close(scans.merge_corospiral(y, x.shape), 2 * x)
        indices = y[0, 0, 0].long().numpy()
        coords = np.stack(np.unravel_index(indices, x.shape[-3:]), axis=1)
        np.testing.assert_array_equal(np.abs(np.diff(coords, axis=0)).sum(axis=1), np.ones(len(coords) - 1))

    def test_patient_score(self):
        weights, mask = radial_maps("cpu")
        residual = torch.full((1, 1, 4, 32, 32), 0.25)
        center, outside, ratio = patch_scores(residual, weights, mask)[0]
        self.assertAlmostEqual(center, 1024.0)
        self.assertEqual(outside, 0.25)
        self.assertAlmostEqual(ratio, 4096.0)
        self.assertEqual(top5_mean([0, 2, 4, 6, 8, 10, 12]), 8)
        self.assertEqual(top5_mean([0, 2]), 1)

    def test_frozen_protocol_and_summary(self):
        holdout = []
        for fold in range(1, 5):
            split, labels = partition(fold)
            self.assertEqual(len(split["train"]), 15)
            self.assertEqual(len(split["test"]), 25)
            self.assertEqual(sum(labels[i] for i in split["test"]), 20)
            holdout.extend(i for i in split["test"] if labels[i] == 0)
        self.assertEqual(len(set(holdout)), 20)
        with (ROOT / "results/asoca.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        keys = {(int(row["fold"]), int(row["seed"])) for row in rows}
        self.assertEqual(keys, {(f, s) for f in range(1, 5) for s in SEEDS})
        self.assertEqual(len(rows), len(keys))
        self.assertAlmostEqual(mean(float(r["auroc"]) for r in rows), 0.8458333333333333)
        self.assertAlmostEqual(mean(float(r["ap"]) for r in rows), 0.9421332876968519)


if __name__ == "__main__":
    unittest.main()
