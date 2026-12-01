"""Synthetic fixtures exercise proposals and human-export integrity, not model accuracy."""
import copy
import csv
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('pattern_review', ROOT / 'scripts/prepare_pattern_review.py')
review = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(review)


class PatternReviewTests(unittest.TestCase):
    def test_proposals_require_visible_geometry(self):
        rules = json.loads((ROOT / 'configs/pattern_annotation_btc_v1.json').read_text())['candidate_rules']
        shapes = [
            ('head_shoulders_top', [(0,98),(18,100),(32,110),(43,103),(56,116),(68,103),(82,110),(95,102)], [32,43,56,68,82]),
            ('double_bottom', [(0,118),(45,115),(58,100),(72,110),(85,100),(95,112)], [58,72,85]),
        ]
        shapes += [(inverse, [(i, 220-v) for i, v in knots], points)
                   for (name, knots, points), inverse in zip(shapes, ['head_shoulders_bottom', 'double_top'])]
        for kind, knots, expected in shapes:
            close = np.interp(np.arange(96), *zip(*knots))
            opens = np.r_[close[0], close[:-1]]
            bars = np.c_[opens, np.maximum(opens, close)+.2, np.minimum(opens, close)-.2, close, np.ones(96)]
            self.assertEqual(review.candidates(bars, rules)[kind]['indices'], expected)
            # Removing the head / middle rebound must eliminate that proposal.
            reduced_knots = [(i, close[expected[0]] if i == expected[len(expected)//2] else v) for i, v in knots]
            changed = bars.copy()
            changed[:, 3] = np.interp(np.arange(96), *zip(*reduced_knots))
            self.assertNotIn(kind, review.candidates(changed, rules))
        flat = np.tile([100., 101., 99., 100., 1.], (96, 1))
        self.assertEqual(review.candidates(flat, rules), {})

    def test_export_integrity_and_partial_review(self):
        bundle = {'protocol_id':'test_only', 'definition_version':'test_only', 'status_rule':{},
                  'samples':[{'sample_id':'fixture', 'decision_time_ms':0, 'bars':[[1,2,0,1,1]]*96}]}
        bundle['bundle_sha256'] = review.bundle_digest(bundle)
        answers = {k:bundle[k] for k in ('protocol_id','definition_version','bundle_sha256')}
        answers['annotations'] = [{'sample_id':'fixture', 'pattern_label':'double_bottom',
            'anchor_indices':[58,72,85], 'formation_status':'forming', 'confidence':'medium',
            'annotator_id':'synthetic_unit_test', 'annotated_at_utc':'2026-11-09T00:00:00Z'}]
        records = review.validate_answers(bundle, answers)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]['source'], 'human_review')
        for field, value in [('sample_id','unknown'), ('anchor_indices',[58,58,85]),
                             ('anchor_indices',[58,72,96]), ('annotator_id',None),
                             ('annotated_at_utc','2026-11-09'), ('formation_status','not_applicable')]:
            bad = copy.deepcopy(answers)
            bad['annotations'][0][field] = value
            with self.assertRaises(ValueError, msg=field):
                review.validate_answers(bundle, bad)
        bad_bundle = copy.deepcopy(bundle)
        bad_bundle['samples'][0]['bars'][0][0] = 999
        with self.assertRaisesRegex(ValueError, 'modified'):
            review.validate_answers(bad_bundle, answers)
        bad = copy.deepcopy(answers)
        bad['annotations'] *= 2
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            review.validate_answers(bundle, bad)
        answers['annotations'][0].update(pattern_label='uncertain', anchor_indices=[], formation_status='not_applicable')
        self.assertEqual(review.validate_answers(bundle, answers)[0]['pattern_label'], 'uncertain')

    def test_four_class_roundtrip_and_version_isolation(self):
        config = json.loads((ROOT / 'configs/pattern_annotation_btc_v2.json').read_text())
        bundle = {'schema_version': review.SCHEMA_VERSION, 'protocol_id': 'synthetic_test_only',
                  'definition_version': config['definition_version'], 'samples': [],
                  'status_rule': config['human_status_rule'], 'label_definitions': review.PATTERNS,
                  'labels': config['labels'], 'bar_columns': ['open','high','low','close','volume'],
                  'bar_interval_ms': 300000, 'context_bars': 96,
                  'geometry_basis': config['geometry_basis'], 'source_partition': 'train'}
        annotations = []
        for i, (name, pattern) in enumerate(review.PATTERNS.items()):
            hs = len(pattern['anchor_roles']) == 5
            points = [32,43,56,68,82] if hs else [58,72,85]
            knots = [(0,98),(18,100),(32,110),(43,103),(56,116),(68,103),(82,110),(95,102)] if hs else [(0,98),(45,101),(58,116),(72,106),(85,116),(95,99)]
            close = np.interp(np.arange(96), *zip(*knots))
            if pattern['polarity'] == -1:
                close = 220-close
            opens = np.r_[close[0],close[:-1]]
            bars = np.c_[opens,np.maximum(opens,close)+.2,np.minimum(opens,close)-.2,close,np.ones(96)].tolist()
            sample_id = f'{i:024x}'
            bundle['samples'].append({'sample_id':sample_id, 'decision_time_ms':28800000,
                                     'input_start_ms':0, 'symbol':'SYNTHETIC_TEST', 'bars':bars})
            annotations.append({'sample_id':sample_id, 'pattern_label':name, 'anchor_indices':points,
                'formation_status':'breakout_observed', 'breakout_direction':'down' if pattern['polarity']==1 else 'up',
                'confidence':'high', 'annotator_id':'synthetic_unit_test', 'annotated_at_utc':'2026-11-09T00:00:00Z', 'notes':'Test fixture, not human gold'})
        bundle['bundle_sha256'] = review.bundle_digest(bundle)
        answers = {k:bundle[k] for k in ('schema_version','protocol_id','definition_version','bundle_sha256')}
        answers['annotations'] = annotations
        records = review.validate_answers(bundle, answers)
        anchors = review.anchor_records(bundle, records)
        self.assertEqual([len(json.loads(r['anchor_indices'])) for r in records], [5,5,3,3])
        self.assertEqual(len(anchors), 16)
        self.assertEqual(anchors[0]['anchor_role'], 'left_shoulder')
        self.assertEqual(anchors[0]['bar_end_ms'], 33*300000)
        self.assertEqual(anchors[5]['close_price'], bundle['samples'][1]['bars'][32][3])
        # Exercise the actual page's save/export code, then validate its JSON in Python.
        # This is a script-level check, not a visual browser rendering test.
        if shutil.which('node'):
            with tempfile.TemporaryDirectory(prefix='cpf_synthetic_ui_') as temp:
                bundle_path, export_path = Path(temp)/'bundle.json', Path(temp)/'answers.json'
                bundle_path.write_text(json.dumps(bundle))
                result = subprocess.run(['node', str(ROOT/'tests/pattern_review_ui_check.cjs'),
                    str(ROOT/'scripts/pattern_review.html'), str(bundle_path), str(export_path)],
                    check=True, capture_output=True, text=True)
                self.assertIn('checks passed', result.stdout)
                self.assertEqual(len(review.validate_answers(bundle, json.loads(export_path.read_text()))), 4)
                subprocess.run([sys.executable, str(ROOT/'scripts/prepare_pattern_review.py'),
                    '--import-annotations', str(export_path), '--bundle', str(bundle_path)],
                    check=True, capture_output=True, text=True)
                annotation_files = list(Path(temp).glob('human_annotations_*.csv'))
                anchor_files = list(Path(temp).glob('human_anchors_*.csv'))
                self.assertEqual((len(annotation_files), len(anchor_files)), (1,1))
                with annotation_files[0].open(newline='') as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))), 4)
                with anchor_files[0].open(newline='') as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))), 16)
        for change in ('direction', 'bad_head', 'legacy', 'extra_field', 'unknown_class'):
            bad = copy.deepcopy(answers)
            if change == 'direction':
                bad['annotations'][1]['breakout_direction'] = 'down'
            elif change == 'bad_head':
                bad['annotations'][0]['anchor_indices'] = [32,43,46,68,82]
            elif change == 'legacy':
                del bad['schema_version']
            elif change == 'extra_field':
                bad['annotations'][0]['future_return'] = 1
            else:
                bad['annotations'][0]['pattern_label'] = 'triangle'
            with self.assertRaises(ValueError, msg=change):
                review.validate_answers(bundle, bad)
        for label in ('other','uncertain'):
            answers['annotations'] = [{**annotations[0], 'pattern_label':label, 'anchor_indices':[],
                                        'formation_status':'not_applicable', 'breakout_direction':'not_applicable'}]
            self.assertEqual(review.anchor_records(bundle, review.validate_answers(bundle, answers)), [])


if __name__ == '__main__':
    unittest.main()
