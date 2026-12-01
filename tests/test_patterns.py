"""Executable smoke contract: fixed labels, temporal isolation, persisted inference."""
import copy
import json
import pickle
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cpf.data import sha256
from cpf.patterns import LABELS, annotation_tools, features, load_dataset, metrics, predict, read_sample_csv, run

ROOT = Path(__file__).resolve().parents[1]


def fixture(root):
    tools = annotation_tools()
    names = ['other','double_bottom','head_shoulders_top','other','double_top','double_bottom',
             'head_shoulders_top','head_shoulders_top','double_bottom','other','double_top','other',
             'other','double_bottom','double_top','other','other','head_shoulders_bottom','double_top',
             'head_shoulders_bottom','uncertain','unannotated']
    bundle = {'protocol_id':'synthetic_only','definition_version':'pattern_close_v2_calibration',
        'schema_version':tools['SCHEMA_VERSION'],'label_definitions':tools['PATTERNS'],
        'labels':LABELS+['uncertain'], 'status_rule':{'pivot_confirm_bars':2,'consecutive_breakout_closes':2,'breakout_buffer_atr':.25},
        'bar_columns':['open','high','low','close','volume'], 'bar_interval_ms':300000,'context_bars':96,
        'geometry_basis':'completed_five_minute_close_prices','source_partition':'train','samples':[]}
    annotations = []
    for i, label in enumerate(names):
        points, close = [], np.full(96,100.)
        if label in tools['PATTERNS']:
            definition = tools['PATTERNS'][label]
            hs = len(definition['anchor_roles'])==5
            knots = [(0,98),(18,100),(32,110),(43,103),(56,116),(68,103),(82,110),(95,102)] if hs else [(0,98),(45,101),(58,116),(72,106),(85,116),(95,99)]
            close = np.interp(np.arange(96), *zip(*knots))
            if definition['polarity']==-1:
                close = 220-close
            points = [32,43,56,68,82] if hs else [58,72,85]
        close = close + i*.01
        opens = np.r_[close[0],close[:-1]]
        bars = np.c_[opens,np.maximum(opens,close)+.2,np.minimum(opens,close)-.2,close,np.arange(96)+i+1].tolist()
        t=1735776000000+(i+1)*96*300000
        sample={'sample_id':f'{i:024x}','symbol':'SYNTHETIC_TEST','decision_time_ms':t,'input_start_ms':t-96*300000,'bars':bars}
        bundle['samples'].append(sample)
        if label!='unannotated':
            annotations.append({'sample_id':sample['sample_id'],'pattern_label':label,'anchor_indices':points,
                'formation_status':'forming' if points else 'not_applicable',
                'breakout_direction':'none' if points else 'not_applicable','confidence':'medium',
                'annotator_id':'synthetic_test','annotated_at_utc':'2026-11-12T00:00:00Z','notes':'synthetic fixture only'})
    bundle['bundle_sha256']=tools['bundle_digest'](bundle)
    answers={k:bundle[k] for k in ('protocol_id','schema_version','definition_version','bundle_sha256')}
    answers['annotations']=annotations
    folder=root/'reports/data';folder.mkdir(parents=True)
    (folder/'samples.json').write_text(json.dumps(bundle))
    (folder/'annotations.json').write_text(json.dumps(answers))
    config=json.loads((ROOT/'configs/pattern_smoke_v1.json').read_text())
    config.update(protocol_id='synthetic_smoke',bundle_path='reports/data/samples.json',annotations_path='reports/data/annotations.json',
        expected_bundle_sha256=bundle['bundle_sha256'],expected_annotations_sha256=sha256((folder/'annotations.json').read_bytes()))
    return config,bundle


class PatternSmokeTests(unittest.TestCase):
    def test_source_snapshot_when_imported_through_symlink(self):
        with tempfile.TemporaryDirectory() as temp:
            alias = Path(temp)/'project_alias'
            alias.symlink_to(ROOT,target_is_directory=True)
            code = '''
import tempfile
from pathlib import Path
from test_patterns import fixture
from cpf.patterns import run
with tempfile.TemporaryDirectory() as temp:
    root=Path(temp)
    config,_=fixture(root)
    output=run(config,root)
    assert (output/'source_hashes.json').is_file()
'''
            result = subprocess.run([sys.executable,'-c',code],cwd=temp,
                env={**os.environ,'PYTHONPATH':os.pathsep.join([str(alias/'src'),str(alias/'tests')])},
                capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)

    def test_digit_only_sample_ids_survive_csv_roundtrip(self):
        expected = ['000000000000000000000010','000000000000000000000011',
                    '000000000000000000000012','000000000000000000000013']
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'predictions.csv'
            path.write_text('sample_id,prediction\n'+''.join(sid+',other\n' for sid in expected))
            frame = read_sample_csv(path)
            self.assertEqual(frame.sample_id.tolist(),expected)
            aligned = frame.set_index('sample_id').loc[expected[::-1]].reset_index()
            self.assertEqual(aligned.sample_id.tolist(),expected[::-1])

    def test_class_probability_order_and_feature_inputs(self):
        result=metrics(np.asarray(LABELS),np.eye(5),LABELS)
        self.assertLess(result['log_loss'],1e-10)
        self.assertEqual(result['accuracy'],1.)
        self.assertEqual(result['macro_f1_all_five_labels'],1.)
        with tempfile.TemporaryDirectory() as temp:
            _,bundle=fixture(Path(temp))
            altered=copy.deepcopy(bundle['samples'])
            for sample in altered:
                sample.update(sample_id='changed',decision_time_ms=0,anchor_indices=[1,2,3],label='other')
            np.testing.assert_array_equal(features(bundle['samples']),features(altered))

    def test_frozen_data_and_overlap_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);config,bundle=fixture(root)
            bad=copy.deepcopy(config);bad['expected_annotations_sha256']='0'*64
            with self.assertRaisesRegex(ValueError,'identity changed'):
                load_dataset(bad,root)
            bundle['samples'][1]['decision_time_ms']-=1
            bundle['samples'][1]['input_start_ms']-=1
            bundle['bundle_sha256']=annotation_tools()['bundle_digest'](bundle)
            (root/config['bundle_path']).write_text(json.dumps(bundle))
            answers=json.loads((root/config['annotations_path']).read_text())
            answers['bundle_sha256']=bundle['bundle_sha256']
            (root/config['annotations_path']).write_text(json.dumps(answers))
            config.update(expected_bundle_sha256=bundle['bundle_sha256'],expected_annotations_sha256=sha256((root/config['annotations_path']).read_bytes()))
            with self.assertRaisesRegex(ValueError,'Overlapping'):
                load_dataset(config,root)

    def test_train_save_reload_predict_end_to_end(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);config,_=fixture(root)
            _,_,fit,_,x=load_dataset(config,root)
            output=run(config,root)
            self.assertEqual(json.loads((output/'status.json').read_text())['status'],'completed')
            manifest=json.loads((output/'fit_manifest.json').read_text())
            self.assertEqual(manifest['partition_counts'],{'train':12,'validation':4,'smoke_eval':4})
            self.assertEqual(manifest['missing_classes_in_training'],['head_shoulders_bottom'])
            self.assertEqual(manifest['evaluation_fit_ids'],fit.iloc[:12].sample_id.tolist())
            with (output/'evaluation_models.pkl').open('rb') as stream:
                saved=pickle.load(stream)
            np.testing.assert_allclose(saved['models']['seq_lr'][0].mean_,x[:12].mean(axis=0),rtol=0,atol=0)
            self.assertEqual(saved['models']['pca_lr'][1].n_samples_,12)
            scores=json.loads((output/'metrics.json').read_text())
            self.assertEqual(scores['smoke_eval']['seq_lr']['unknown_to_training_count'],2)
            predictions,path=predict(output,root/config['bundle_path'],root)
            self.assertEqual(len(predictions),22)
            self.assertEqual(int(predictions.used_for_this_model_fit.sum()),20)
            np.testing.assert_allclose(predictions[['p_'+label for label in LABELS]].sum(axis=1),1.)
            self.assertTrue(path.is_file())
            self.assertTrue(path.with_suffix('.json').is_file())


if __name__=='__main__':
    unittest.main()
