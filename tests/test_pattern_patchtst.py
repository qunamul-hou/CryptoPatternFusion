"""PatchTST contract: shared channel encoder and unchanged experiment partitions."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from test_patterns import fixture


@unittest.skipUnless(importlib.util.find_spec('torch'), 'PatchTST execution requires PyTorch')
class PatternPatchTSTTests(unittest.TestCase):
    def test_channel_independence_positions_and_full_window_coverage(self):
        import torch
        from cpf.patchtst import PatchTST
        torch.set_num_threads(2)
        torch.manual_seed(11)
        model = PatchTST(classes=5, dropout=0.).eval()
        values = torch.randn(2, 5, 96)
        altered = values.clone(); altered[:, 4] += 10
        with torch.inference_mode():
            encoded = model.encode(values)
            changed = model.encode(altered)
        self.assertEqual(encoded.shape, (2, 5, 8, 32))
        self.assertEqual(model(values).shape, (2, 5))
        torch.testing.assert_close(encoded[:, :4], changed[:, :4], rtol=0, atol=0)
        self.assertFalse(torch.equal(encoded[:, 4], changed[:, 4]))
        self.assertFalse(torch.equal(model.layers[0].linear1.weight, model.layers[1].linear1.weight))
        with self.assertRaisesRegex(ValueError, 'coverage'):
            PatchTST(classes=5, patch_len=13, stride=12)
        with self.assertRaisesRegex(ValueError, 'expects'):
            model(torch.zeros(2, 5, 97))

    def test_train_compare_reload_and_reject_different_tcn_budget(self):
        import torch
        from cpf.data import sha256
        from cpf.patterns import LABELS, load_dataset, read_sample_csv, run as cpu_run
        from cpf.pattern_deep import probabilities, restore, run
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); config, _ = fixture(root); (root/'configs').mkdir()
            (root/'configs/pattern_smoke_v1.json').write_text(json.dumps(config))
            baseline = cpu_run(config, root)
            settings = {'run_name':'pattern_tcn_test', 'pattern_config':'configs/pattern_smoke_v1.json',
                'cpu_baseline_run':str(baseline.relative_to(root)), 'device':'cpu', 'epochs':2,
                'channels':4, 'dropout':0., 'learning_rate':.001, 'weight_decay':.0001, 'seed':11}
            tcn = run(settings, root)
            frozen = {p.name:sha256(p.read_bytes()) for p in tcn.iterdir() if p.is_file()}
            settings.update(run_name='pattern_patchtst_test', architecture='patchtst',
                tcn_baseline_run=str(tcn.relative_to(root)), patch_len=12, stride=12,
                d_model=8, n_heads=2, n_layers=2, d_ff=16)
            settings.pop('channels')
            output = run(settings, root)
            self.assertEqual(json.loads((output/'status.json').read_text())['status'], 'completed')
            self.assertTrue(json.loads((output/'smoke_checks.json').read_text())['checkpoint_reload_replayed_exactly'])
            comparison = pd.read_csv(output/'comparison.csv')
            self.assertEqual(set(comparison.model), {'prior','seq_lr','pca_lr','tcn','patchtst'})
            self.assertEqual(len(comparison), 10)
            np.testing.assert_allclose(comparison.loc[comparison.model.eq('tcn'),'log_loss'],
                pd.read_csv(tcn/'comparison.csv').loc[lambda df:df.model.eq('tcn'),'log_loss'])
            manifest = json.loads((output/'fit_manifest.json').read_text())
            history = json.loads((output/'history.json').read_text())
            self.assertEqual(manifest['selected_epoch'], min(history,key=lambda row:row['validation_log_loss'])['epoch'])
            self.assertFalse(manifest['unsupervised_training'])
            self.assertEqual(manifest['missing_classes_in_training'], ['head_shoulders_bottom'])
            _, _, known, _, x = load_dataset(config, root)
            model, saved = restore(output/'evaluation_best.pt', 'cpu')
            self.assertEqual(saved['architecture'], 'patchtst')
            self.assertEqual(saved['fit_ids'], known.iloc[:12].sample_id.tolist())
            np.testing.assert_allclose(saved['scaler_mean'], x[:12].mean(axis=0), rtol=0, atol=0)
            self.assertEqual(len(saved['model_labels']), 4)
            frame = read_sample_csv(output/'smoke_eval_patchtst_predictions.csv')
            p = probabilities(model, x[-4:], saved, 'cpu')
            np.testing.assert_allclose(frame[['p_'+label for label in LABELS]], p, rtol=1e-12, atol=1e-12)
            self.assertTrue((frame.p_head_shoulders_bottom == 0).all())
            self.assertFalse(frame.used_for_this_model_fit.any())
            _, demo = restore(output/'demo_model.pt', 'cpu')
            self.assertEqual(demo['fit_ids'], known.sample_id.tolist())
            self.assertEqual(len(demo['model_labels']), 5)
            self.assertEqual(len(read_sample_csv(output/'demo_predictions.csv')), 2)
            self.assertEqual(frozen, {p.name:sha256(p.read_bytes()) for p in tcn.iterdir() if p.is_file()})
            with self.assertRaisesRegex(ValueError, 'budgets/settings differ'):
                run({**settings, 'epochs':3}, root)


if __name__ == '__main__':
    unittest.main()
