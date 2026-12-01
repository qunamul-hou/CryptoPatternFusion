"""Boundary, mask and persisted-prediction checks using explicitly synthetic data."""
import importlib.util
import json
import pickle
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from cpf.data import COLUMNS, sha256
from cpf.pattern_ssl_data import load_unlabeled, prepare
from cpf.patterns import LABELS, load_dataset, read_sample_csv
from test_patterns import fixture


def synthetic_setup(root):
    config, _ = fixture(root); (root/'configs').mkdir()
    (root/'configs/pattern_smoke_v1.json').write_text(json.dumps(config))
    _, _, known, _, _ = load_dataset(config,root)
    start = pd.Timestamp('2025-01-01',tz='UTC').value//1_000_000
    end = int(known.decision_time_ms.max())
    times = np.arange(start,end,60000,dtype=np.int64); index=np.arange(len(times))
    close = 100+np.sin(index/43)+index*.0005; opens=np.r_[close[0],close[:-1]]
    minutes = pd.DataFrame(np.column_stack([times,opens,np.maximum(opens,close)+.2,
        np.minimum(opens,close)-.2,close,np.ones(len(times)),times+59999,
        np.ones((len(times),4)),np.zeros(len(times))]),columns=COLUMNS)
    funding = pd.DataFrame({'calc_time':times[::480],'last_funding_rate':np.zeros(len(times[::480]))})
    raw=root/'data/raw';raw.mkdir(parents=True);objects=[]
    for kind,frame,name in [('klines',minutes,'SYNTHETIC_TEST-1m-2025-01'),
                            ('fundingRate',funding,'SYNTHETIC_TEST-fundingRate-2025-01')]:
        path=raw/(name+'.zip')
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(name+'.csv',frame.rename(columns={'bar_start_ms':'open_time'}).to_csv(index=False))
        objects.append({'kind':kind,'path':str(path.relative_to(root)),'sha256':sha256(path.read_bytes())})
    (raw/'manifest.json').write_text(json.dumps({'objects':objects}))
    settings={'run_name':'pattern_ssl_test','architecture':'patchtst','experiment':'masked_representation',
        'pattern_config':'configs/pattern_smoke_v1.json','raw_manifest_path':'data/raw/manifest.json',
        'unlabeled_start_utc':'2025-01-01','unlabeled_stride_bars':96,'unlabeled_data_dir':'reports/unlabeled',
        'device':'cpu','pretrain_epochs':2,'batch_size':8,'mask_ratio':.5,
        'patch_len':12,'stride':12,'d_model':8,'n_heads':2,'n_layers':2,'d_ff':16,'dropout':0.,
        'learning_rate':.001,'weight_decay':.0001,'logistic_C':1.,'seed':11}
    return settings, config, known


class UnlabeledDataTests(unittest.TestCase):
    def test_prepare_identity_and_reject_future_or_label_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);settings,_,known=synthetic_setup(root)
            folder=prepare(settings,root)
            manifest,table,x=load_unlabeled(settings,root,known)
            self.assertEqual(x.shape,(len(table),480))
            self.assertLessEqual(int(table.decision_time_ms.max()),int(known.loc[known.partition.eq('train'),'decision_time_ms'].max()))
            self.assertEqual(prepare(settings,root),folder)
            with np.load(folder/'windows.npz',allow_pickle=False) as data:
                arrays={name:data[name] for name in data.files}
            arrays['human_label']=np.asarray(['other']*len(table))
            np.savez_compressed(folder/'windows.npz',**arrays)
            manifest['files_sha256']['windows.npz']=sha256((folder/'windows.npz').read_bytes())
            (folder/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'labels or extra fields'):
                load_unlabeled(settings,root,known)
            arrays.pop('human_label')
            arrays['decision_time_ms'][-1]=int(known.decision_time_ms.max())
            arrays['input_start_ms'][-1]=arrays['decision_time_ms'][-1]-96*300000
            table.loc[table.index[-1],['decision_time_ms','input_start_ms']]=[arrays['decision_time_ms'][-1],arrays['input_start_ms'][-1]]
            table.to_csv(folder/'windows.csv',index=False)
            np.savez_compressed(folder/'windows.npz',**arrays)
            manifest['max_window_end_ms']=int(arrays['decision_time_ms'][-1])
            manifest['files_sha256']={name:sha256((folder/name).read_bytes()) for name in ('windows.npz','windows.csv')}
            (folder/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'temporal leakage'):
                load_unlabeled(settings,root,known)


@unittest.skipUnless(importlib.util.find_spec('torch'),'Self-supervised checks require PyTorch')
class MaskedRepresentationTests(unittest.TestCase):
    def test_masked_values_are_hidden_and_loss_uses_only_masked_patches(self):
        import torch
        from cpf.patchtst import PatchTST
        from cpf.pattern_ssl import masked_mse,patch_mask
        torch.set_num_threads(2);torch.manual_seed(11)
        model=PatchTST(classes=5,d_model=8,n_heads=2,d_ff=16,dropout=0.).eval()
        values=torch.randn(2,5,96)
        mask=patch_mask(2,5,8,.5,torch.Generator().manual_seed(11),'cpu')
        self.assertTrue((mask.sum(-1)==4).all())
        changed=values.clone().reshape(2,5,8,12)
        changed[mask]=999.
        torch.testing.assert_close(model.encode(values,mask),model.encode(changed.reshape(2,5,96),mask),rtol=0,atol=0)
        target=torch.zeros(2,5,8,12);prediction=target.clone();prediction[~mask]=100.
        self.assertEqual(float(masked_mse(prediction,target,mask)),0.)
        prediction[mask]=2.
        self.assertEqual(float(masked_mse(prediction,target,mask)),4.)
        with self.assertRaisesRegex(ValueError,'boolean'):
            model.encode(values,mask.float())

    def test_pair_train_freeze_restore_and_unchanged_frozen_baselines(self):
        import torch
        from cpf.patterns import run as cpu_run
        from cpf.pattern_deep import run as supervised_run
        from cpf.pattern_ssl import ARMS,predict_saved,restore_encoder,run,state_digest
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);settings,config,known=synthetic_setup(root);prepare(settings,root)
            baseline=cpu_run(config,root)
            supervised={'run_name':'pattern_tcn_test','pattern_config':settings['pattern_config'],
                'cpu_baseline_run':str(baseline.relative_to(root)),'device':'cpu','epochs':1,'channels':4,
                'dropout':0.,'learning_rate':.001,'weight_decay':.0001,'seed':11}
            tcn=supervised_run(supervised,root)
            supervised.update(architecture='patchtst',run_name='pattern_patchtst_test',
                tcn_baseline_run=str(tcn.relative_to(root)),**{key:settings[key] for key in
                    ['patch_len','stride','d_model','n_heads','n_layers','d_ff']})
            supervised.pop('channels');patch=supervised_run(supervised,root)
            snapshots={str(p):sha256(p.read_bytes()) for folder in [baseline,tcn,patch] for p in folder.iterdir() if p.is_file()}
            settings.update(cpu_baseline_run=str(baseline.relative_to(root)),tcn_baseline_run=str(tcn.relative_to(root)),
                patchtst_baseline_run=str(patch.relative_to(root)))
            output=run(settings,root)
            self.assertEqual(json.loads((output/'status.json').read_text())['status'],'completed')
            self.assertTrue(json.loads((output/'smoke_checks.json').read_text())['serialized_predictions_replayed_exactly'])
            comparison=pd.read_csv(output/'comparison.csv');self.assertEqual(len(comparison),14)
            _,_,_,all_x,_=load_dataset(config,root)
            manifest=json.loads((output/'fit_manifest.json').read_text())
            self.assertEqual(manifest['evaluation_fit_ids'],known.iloc[:12].sample_id.tolist())
            self.assertEqual(manifest['head_scaler_fit_ids'],manifest['evaluation_fit_ids'])
            self.assertNotEqual(manifest['initial_encoder_sha256'],manifest['masked_encoder_sha256'])
            for arm in ARMS:
                model,saved=restore_encoder(output/ARMS[arm],'cpu')
                self.assertFalse(any(p.requires_grad for p in model.parameters()))
                self.assertEqual(state_digest(model),saved['state_sha256'])
                with (output/f'{arm}_evaluation.pkl').open('rb') as stream:head=pickle.load(stream)
                self.assertEqual(head['fit_ids'],known.iloc[:12].sample_id.tolist())
                with np.load(output/'embeddings.npz') as data:
                    expected=data[arm][:12]
                np.testing.assert_allclose(head['model'][0].mean_,expected.mean(axis=0),rtol=0,atol=0)
                p=predict_saved(output,arm,all_x,'cpu')
                self.assertTrue((p[:,LABELS.index('head_shoulders_bottom')]==0).all())
                frame=read_sample_csv(output/f'demo_{arm}_predictions.csv');self.assertEqual(len(frame),2)
                self.assertFalse(frame.used_for_this_model_fit.any())
                self.assertEqual(set(frame.fit_flag_scope),{'supervised_classifier_only'})
                evaluation=read_sample_csv(output/f'smoke_eval_{arm}_predictions.csv')
                self.assertFalse(evaluation.input_overlaps_pretraining_period.any())
            paired=pd.read_csv(output/'paired_comparison.csv')
            scores=json.loads((output/'metrics.json').read_text())
            for row in paired.itertuples():
                self.assertAlmostEqual(row.delta_log_loss_random_minus_masked,
                    scores[row.partition]['random_patch_lr']['log_loss']-scores[row.partition]['masked_patch_lr']['log_loss'])
            self.assertEqual(snapshots,{name:sha256(Path(name).read_bytes()) for name in snapshots})


if __name__=='__main__':
    unittest.main()
