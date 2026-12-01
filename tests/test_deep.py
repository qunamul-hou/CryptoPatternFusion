"""Optional PyTorch protocol checks; the original CPU installation stays usable."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is only required in the deep-training environment")
class DeepTests(unittest.TestCase):
    def test_causal_encoder_and_train_only_scaler(self):
        import torch
        from cpf.deep import TCN, check_events, standardized_views

        torch.manual_seed(11)
        torch.set_num_threads(2)
        model = TCN(channels=4, dropout=0).eval()
        values = torch.randn(2, 5, 96)
        changed = values.clone()
        changed[:, :, 60:] += 100
        with torch.inference_mode():
            self.assertTrue(torch.equal(model.encoder(values)[:, :, :60], model.encoder(changed)[:, :, :60]))
        raw = np.random.default_rng(11).normal(size=(4, 480)).astype(np.float32)
        train = np.array([True, True, False, False])
        scaled, scaler = standardized_views(raw, train)
        altered = raw.copy()
        altered[~train] += 1000
        other, other_scaler = standardized_views(altered, train)
        np.testing.assert_array_equal(scaler.mean_, other_scaler.mean_)
        self.assertTrue(torch.equal(scaled[train], other[train]))
        events = pd.DataFrame({"sample_id": ["a"], "decision_time_ms": [1735689600000], "label": [1.0]})
        wrong = events.copy()
        wrong.loc[0, "decision_time_ms"] += 1
        with self.assertRaisesRegex(ValueError, "decision_time_ms"):
            check_events(events, wrong)

    def test_validation_checkpoint_reloads_and_predicts(self):
        import torch
        from cpf.deep import TCN, fit, predict, standardized_views, validate_settings

        settings = {"run_name": "check", "base_config": "configs/pilot.json", "seeds": [11], "device": "cpu",
                    "epochs": 2, "batch_size": 3, "channels": 4, "dropout": 0., "learning_rate": .001, "weight_decay": .0001}
        validate_settings(settings)
        torch.manual_seed(11)
        torch.set_num_threads(2)
        raw = np.random.default_rng(11).normal(size=(12, 480)).astype(np.float32)
        mask = np.arange(12) < 9
        values, scaler = standardized_views(raw, mask)
        model = TCN(channels=4, dropout=0)
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory)
            epoch = fit(model, values[:9], np.tile([-1, 0, 1], 3), values[9:], np.array([-1, 0, 1]),
                        settings, 11, destination, scaler)
            self.assertIn(epoch, (1, 2))
            saved = torch.load(destination / "seed11_best.pt", weights_only=True)
            self.assertEqual(saved["epoch"], epoch)
            restored = TCN(channels=4, dropout=0)
            restored.load_state_dict(saved["state_dict"])
            actual = predict(model, values[9:], 3, "cpu")
            np.testing.assert_array_equal(actual, predict(restored, values[9:], 3, "cpu"))
            np.testing.assert_allclose(actual.sum(axis=1), 1)
            self.assertTrue(np.isfinite(actual).all())


if __name__ == "__main__":
    unittest.main()
