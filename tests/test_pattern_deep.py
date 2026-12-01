"""Run the actual tiny TCN contract where PyTorch is available."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from test_patterns import fixture


@unittest.skipUnless(importlib.util.find_spec('torch'),'Pattern TCN execution requires the cloud PyTorch environment')
class PatternDeepTests(unittest.TestCase):
    def test_tcn_human_labels_same_split_checkpoint_and_predictions(self):
        import torch
        from cpf.deep import TCN
        from cpf.patterns import run as cpu_run
        from cpf.pattern_deep import run,restore
        torch.set_num_threads(2)
        self.assertEqual(TCN(channels=4)(torch.zeros(2,5,96)).shape,(2,3))
        self.assertEqual(TCN(channels=4,classes=5)(torch.zeros(2,5,96)).shape,(2,5))
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);config,_=fixture(root);(root/'configs').mkdir()
            (root/'configs/pattern_smoke_v1.json').write_text(json.dumps(config))
            baseline=cpu_run(config,root)
            settings={'run_name':'pattern_tcn_test','pattern_config':'configs/pattern_smoke_v1.json',
                'cpu_baseline_run':str(baseline.relative_to(root)),'device':'cpu','epochs':2,
                'channels':4,'dropout':0.,'learning_rate':.001,'weight_decay':.0001,'seed':11}
            output=run(settings,root)
            check=json.loads((output/'smoke_checks.json').read_text())
            self.assertEqual(check['status'],'passed')
            self.assertEqual(check['known_label_count'],20)
            self.assertEqual(check['demo_predictions'],2)
            _,evaluation=restore(output/'evaluation_best.pt','cpu')
            _,demo=restore(output/'demo_model.pt','cpu')
            self.assertEqual(len(evaluation['fit_ids']),12)
            self.assertEqual(len(evaluation['model_labels']),4)
            self.assertEqual(len(demo['fit_ids']),20)
            self.assertEqual(len(demo['model_labels']),5)
            evaluation.pop('architecture')
            legacy = output/'legacy_tcn.pt'
            torch.save(evaluation,legacy)
            old_model,old_saved=restore(legacy,'cpu')
            self.assertIsInstance(old_model,TCN)
            self.assertEqual(old_saved['fit_ids'],evaluation['fit_ids'])


if __name__=='__main__':
    unittest.main()
