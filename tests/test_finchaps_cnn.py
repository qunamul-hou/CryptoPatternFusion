"""Ensure the GAF features preserve the distinction between a top and a bottom."""

import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class FinChapsCnnTests(unittest.TestCase):
    def test_gaf_matches_angle_definition_and_distinguishes_price_inversion(self):
        import torch
        from scripts.train_finchaps_cnn import GramianSummationField, unit_scale

        top = -(np.linspace(-1, 1, 200, dtype=np.float32) ** 2)
        curves = unit_scale(np.stack([top, -top]))
        angles = np.arccos(curves.reshape(2, 50, 4).mean(axis=2))
        expected = np.cos(angles[:, :, None] + angles[:, None, :])
        transformed = GramianSummationField()(torch.tensor(curves)[:, None]).numpy()[:, 0]
        np.testing.assert_allclose(transformed, expected, atol=4e-6)
        self.assertFalse(np.allclose(transformed[0], transformed[1]))
