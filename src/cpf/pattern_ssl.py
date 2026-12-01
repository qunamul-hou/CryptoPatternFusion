"""Paired random/masked-pretrained frozen PatchTST encoders with identical LR heads."""
import copy
import hashlib
import json
import pickle
import re
import shutil
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .pattern_deep import model_parameters, tensor  # Sets deterministic CUDA workspace before torch import.
import torch
from torch import nn

from .data import sha256
from .experiment import write_json
from .patchtst import PatchTST
from .pattern_ssl_data import load_unlabeled, project_path, training_identity
from .patterns import LABELS, load_dataset, metrics, prediction_frame, probabilities, read_sample_csv

ARMS = {'random_patch_lr':'random_encoder.pt', 'masked_patch_lr':'masked_encoder.pt'}


def encoder(settings):
    model = PatchTST(classes=5, **model_parameters(settings))
    model.head = nn.Identity()  # Classification is performed by a separately fitted LR.
    return model


def state_digest(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode()); digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def patch_mask(batch, channels, count, ratio, generator, device):
    masked_count = int(count*ratio)
    if not 0 < masked_count < count:
        raise ValueError('Mask at least one patch and leave at least one visible')
    indices = torch.rand(batch, count, generator=generator).argsort(dim=1)[:, :masked_count]
    mask = torch.zeros(batch, count, dtype=torch.bool).scatter_(1, indices, True)
    return mask[:, None, :].expand(-1, channels, -1).to(device)


def masked_mse(prediction, target, mask):
    if mask.dtype != torch.bool or mask.shape != target.shape[:-1] or prediction.shape != target.shape or not mask.any():
        raise ValueError('Invalid masked reconstruction target/mask')
    return (prediction-target).square().mean(dim=-1)[mask].mean()


def pretrain(model, values, settings):
    decoder = nn.Linear(settings['d_model'], settings['patch_len']).to(settings['device'])
    target = values.unfold(-1, settings['patch_len'], settings['stride'])
    count = target.shape[2]
    mask_rng = torch.Generator().manual_seed(settings['seed']+23)
    order_rng = torch.Generator().manual_seed(settings['seed']+17)
    fixed_mask = patch_mask(len(values), 5, count, settings['mask_ratio'],
        torch.Generator().manual_seed(settings['seed']+71), settings['device'])

    def diagnostic():
        model.eval(); decoder.eval()
        with torch.inference_mode():
            return float(masked_mse(decoder(model.encode(values, fixed_mask)), target, fixed_mask).cpu())

    before = diagnostic()
    optimizer = torch.optim.AdamW(list(model.parameters())+list(decoder.parameters()),
        lr=settings['learning_rate'], weight_decay=settings['weight_decay'])
    history = []
    # ponytail: the fixed ~450-window corpus fits in memory; stream windows when this grows.
    for epoch in range(1, settings['pretrain_epochs']+1):
        model.train(); decoder.train(); total, examples = 0., 0
        for indices in torch.randperm(len(values), generator=order_rng).split(settings['batch_size']):
            batch = values[indices.to(values.device)]
            mask = patch_mask(len(batch), 5, count, settings['mask_ratio'], mask_rng, settings['device'])
            optimizer.zero_grad(set_to_none=True)
            prediction = decoder(model.encode(batch, mask))
            loss = masked_mse(prediction, batch.unfold(-1, settings['patch_len'], settings['stride']), mask)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite masked reconstruction loss')
            loss.backward()
            nn.utils.clip_grad_norm_(list(model.parameters())+list(decoder.parameters()), 1., error_if_nonfinite=True)
            optimizer.step(); total += float(loss.detach().cpu())*len(batch); examples += len(batch)
        record = {'epoch':epoch, 'train_masked_mse':total/examples}
        history.append(record)
        print(f'SSL epoch={epoch}/{settings["pretrain_epochs"]} masked_mse={record["train_masked_mse"]:.6f}', flush=True)
    after = diagnostic()
    if not np.isfinite([before, after]).all():
        raise ValueError('Non-finite reconstruction diagnostic')
    return history, decoder.state_dict(), {'scope':'training_windows_only_same_fixed_masks',
        'before_training':before, 'after_training':after, 'used_for_checkpoint_selection':False}


def embeddings(model, x, saved, device, batch_size):
    model.eval()
    result = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            values = tensor(x[start:start+batch_size], saved['scaler_mean'], saved['scaler_scale'], device)
            result.append(model.encode(values).mean(dim=2).flatten(start_dim=1).double().cpu().numpy())
    return np.concatenate(result)


def restore_encoder(path, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved['labels']!=LABELS or saved['feature_version']!='ohlcv_window_v1' or saved['encoder_kind']!='frozen_patchtst_v1':
        raise ValueError('Encoder label/feature version differs')
    model = encoder(saved).to(device)
    model.load_state_dict(saved['state_dict']); model.eval().requires_grad_(False)
    if state_digest(model)!=saved['state_sha256']:
        raise ValueError('Encoder state identity differs')
    return model, saved


def predict_saved(run_dir, arm, x, device='cpu', demo=False):
    """Replay this project's own trusted LR artifacts and weights-only encoder files."""
    if arm not in ARMS:
        raise ValueError('Unknown representation arm')
    suffix = 'demo' if demo else 'evaluation'
    with (run_dir/f'{arm}_{suffix}.pkl').open('rb') as stream:
        head = pickle.load(stream)
    checkpoint = run_dir/ARMS[arm]
    if (head['labels']!=LABELS or head['feature_version']!='ohlcv_window_v1'
            or head['encoder_sha256']!=sha256(checkpoint.read_bytes())):
        raise ValueError('Classifier and encoder identity differs')
    model, saved = restore_encoder(checkpoint, device)
    z = embeddings(model, x, saved, device, head['inference_batch_size'])
    return probabilities(head['model'], z)


def representation_frame(rows, p, fit_ids, fit_time, unlabeled):
    frame = prediction_frame(rows, p, fit_ids, fit_time)
    frame['fit_flag_scope'] = 'supervised_classifier_only'
    frame['input_overlaps_pretraining_period'] = (
        rows.input_start_ms.lt(unlabeled.decision_time_ms.max())
        & rows.decision_time_ms.gt(unlabeled.input_start_ms.min())).to_numpy()
    return frame


def run(settings, root):
    if (settings['experiment']!='masked_representation' or settings['architecture']!='patchtst'
            or not re.fullmatch(r'[A-Za-z0-9_-]+', settings['run_name'])
            or settings['device'] not in ('cpu','cuda') or settings['stride']!=settings['patch_len']
            or any(type(settings[key]) is not int or settings[key]<1 for key in ('pretrain_epochs','batch_size'))
            or type(settings['seed']) is not int or not 0<=settings['seed']<2**32
            or not 0<settings['mask_ratio']<1 or not 0<=settings['dropout']<1
            or any(not np.isfinite(settings[key]) or settings[key]<=0 for key in ('learning_rate','logistic_C'))
            or not np.isfinite(settings['weight_decay']) or settings['weight_decay']<0):
        raise ValueError('Invalid masked representation settings')
    if settings['device']=='cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    config = json.loads(project_path(root, settings['pattern_config']).read_text())
    bundle, metadata, known, all_x, x = load_dataset(config, root)
    data_manifest, unlabeled, unlabeled_x = load_unlabeled(settings, root, known)
    if settings['logistic_C']!=config['logistic_C']:
        raise ValueError('Use the fixed original classifier C')
    cutoff, _ = training_identity(known)
    train = known.partition.eq('train').to_numpy(); y = known.label.to_numpy()
    references = {name:project_path(root, settings['cpu_baseline_run']) for name in ('prior','seq_lr','pca_lr')}
    references.update(tcn=project_path(root, settings['tcn_baseline_run']),
                      patchtst=project_path(root, settings['patchtst_baseline_run']))
    for path in set(references.values()):
        if json.loads((path/'status.json').read_text())['status']!='completed' or json.loads((path/'config.json').read_text())!=config:
            raise ValueError('A completed matching frozen baseline is required')
        pd.testing.assert_frame_equal(read_sample_csv(path/'dataset.csv'), known)
    original_patch = json.loads((references['patchtst']/'settings.json').read_text())
    if model_parameters(original_patch)!=model_parameters(settings):
        raise ValueError('Use the same PatchTST encoder architecture')
    with np.load(references['prior']/'features.npz', allow_pickle=False) as frozen:
        np.testing.assert_array_equal(frozen['sample_id'], metadata.sample_id.to_numpy(dtype=str))
        np.testing.assert_allclose(frozen['x'], all_x, rtol=1e-12, atol=1e-12)
    torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False; torch.set_num_threads(2)
    torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False); torch.backends.cuda.enable_math_sdp(True)
    torch.backends.mha.set_fastpath_enabled(False); torch.manual_seed(settings['seed'])
    output = root/'artifacts'/(settings['run_name']+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8])
    output.mkdir(parents=True); write_json(output/'status.json', {'status':'running'})
    try:
        write_json(output/'settings.json', settings); write_json(output/'config.json', config)
        write_json(output/'samples.json', bundle)
        (output/'annotations.json').write_bytes((root/config['annotations_path']).read_bytes())
        known.to_csv(output/'dataset.csv', index=False)
        data_folder = project_path(root, settings['unlabeled_data_dir'])
        for filename in ('windows.npz','windows.csv','manifest.json'):
            shutil.copy2(data_folder/filename, output/('unlabeled_'+filename))
        baseline_manifest = {}
        for name,path in references.items():
            files = ['status.json','config.json','dataset.csv']+[f'{part}_{name}_predictions.csv' for part in ('validation','smoke_eval')]
            baseline_manifest[name] = {'run_dir':str(path.relative_to(root)),
                'files_sha256':{filename:sha256((path/filename).read_bytes()) for filename in files}}
        write_json(output/'baseline_manifest.json', baseline_manifest)
        scaler = StandardScaler().fit(unlabeled_x)
        common = {'encoder_kind':'frozen_patchtst_v1','feature_version':'ohlcv_window_v1','labels':LABELS,
            'architecture':'patchtst',**model_parameters(settings), 'seed':settings['seed'],
            'scaler_mean':scaler.mean_.tolist(),'scaler_scale':scaler.scale_.tolist(),
            'pretraining_cutoff_ms':cutoff,'unlabeled_fit_ids':unlabeled.sample_id.tolist(),
            'unlabeled_manifest_sha256':sha256((data_folder/'manifest.json').read_bytes())}
        random_encoder = encoder(settings).to(settings['device'])
        masked_encoder = copy.deepcopy(random_encoder)
        initial_hash = state_digest(random_encoder)
        if initial_hash!=state_digest(masked_encoder):
            raise ValueError('Paired encoders must start with identical weights')
        values = tensor(unlabeled_x, scaler.mean_, scaler.scale_, settings['device'])
        history, decoder_state, diagnostic = pretrain(masked_encoder, values, settings)
        trained_hash = state_digest(masked_encoder)
        if trained_hash==initial_hash or state_digest(random_encoder)!=initial_hash:
            raise ValueError('Masked encoder must change and random control must remain unchanged')
        write_json(output/'pretrain_history.json', history); write_json(output/'reconstruction_diagnostic.json', diagnostic)
        encoders = {'random_patch_lr':random_encoder, 'masked_patch_lr':masked_encoder}
        for arm,model in encoders.items():
            model.eval().requires_grad_(False)
            torch.save({**common,'state_dict':model.state_dict(),'state_sha256':state_digest(model),
                'initial_state_sha256':initial_hash,'pretrain_epochs':0 if arm=='random_patch_lr' else settings['pretrain_epochs'],
                'reconstruction_state_dict':None if arm=='random_patch_lr' else decoder_state}, output/ARMS[arm])
        result = {part:{} for part in ('validation','smoke_eval')}; tables = []; encoded = {}
        seen = [label for label in LABELS if label in set(y[train])]
        for part in result:
            expected = known.loc[known.partition.eq(part)].reset_index(drop=True)
            for name,path in references.items():
                frame = read_sample_csv(path/f'{part}_{name}_predictions.csv')
                if not frame.sample_id.is_unique or set(frame.sample_id)!=set(expected.sample_id):
                    raise ValueError('Frozen baseline sample identity differs')
                frame = frame.set_index('sample_id').loc[expected.sample_id].reset_index()
                if frame.human_label.tolist()!=expected.label.tolist() or frame.used_for_this_model_fit.any():
                    raise ValueError('Frozen baseline labels or fit flags differ')
                score = metrics(expected.label.to_numpy(), frame[['p_'+label for label in LABELS]].to_numpy(), seen)
                original_row = pd.read_csv(references['patchtst']/'comparison.csv').loc[lambda d:(d.partition==part)&(d.model==name)]
                if len(original_row)!=1 or not np.isclose(float(original_row.iloc[0].log_loss),score['log_loss'],rtol=1e-12,atol=1e-12):
                    raise ValueError('Frozen baseline comparison score differs')
                tables.append({'partition':part,'model':name,**{key:score[key] for key in ('n','accuracy','macro_f1_all_five_labels','log_loss')}})
        demo_mask = ~metadata.sample_id.isin(known.sample_id)
        max_fit_time = int(known.decision_time_ms.max())
        for arm,model in encoders.items():
            frozen_hash = state_digest(model)
            # Fixed one-window inference makes subset replay use identical attention shapes.
            z = embeddings(model, all_x, common, settings['device'], 1); encoded[arm] = z
            known_z = z[metadata.sample_id.isin(known.sample_id)]
            head = make_pipeline(StandardScaler(),LogisticRegression(C=settings['logistic_C'],max_iter=2000,random_state=settings['seed']))
            head.fit(known_z[train], y[train])
            demo_head = make_pipeline(StandardScaler(),LogisticRegression(C=settings['logistic_C'],max_iter=2000,random_state=settings['seed']))
            demo_head.fit(known_z, y)
            for suffix,fitted,fit_ids,fit_time in (
                    ('evaluation',head,known.loc[train,'sample_id'].tolist(),cutoff),
                    ('demo',demo_head,known.sample_id.tolist(),max_fit_time)):
                with (output/f'{arm}_{suffix}.pkl').open('wb') as stream:
                    pickle.dump({'model':fitted,'labels':LABELS,'feature_version':'ohlcv_window_v1',
                        'fit_ids':fit_ids,'max_fit_decision_time_ms':fit_time,
                        'encoder_sha256':sha256((output/ARMS[arm]).read_bytes()),'inference_batch_size':1},stream)
            for part in result:
                mask = known.partition.eq(part).to_numpy(); rows = known.loc[mask].reset_index(drop=True)
                p = probabilities(head,known_z[mask]); score = metrics(y[mask],p,seen); result[part][arm] = score
                frame = representation_frame(rows,p,known.loc[train,'sample_id'],cutoff,unlabeled); frame['human_label'] = y[mask]
                frame.to_csv(output/f'{part}_{arm}_predictions.csv',index=False)
                pd.DataFrame(score['confusion_matrix'],index=LABELS,columns=LABELS).to_csv(output/f'{part}_{arm}_confusion.csv')
                tables.append({'partition':part,'model':arm,**{key:score[key] for key in ('n','accuracy','macro_f1_all_five_labels','log_loss')}})
                np.testing.assert_allclose(p,predict_saved(output,arm,x[mask],settings['device']),rtol=0,atol=0)
            p = probabilities(demo_head,z[demo_mask])
            frame = representation_frame(metadata.loc[demo_mask].reset_index(drop=True),p,known.sample_id,max_fit_time,unlabeled)
            frame['annotation_state'] = metadata.loc[demo_mask,'label'].to_numpy()
            frame.to_csv(output/f'demo_{arm}_predictions.csv',index=False)
            np.testing.assert_allclose(p,predict_saved(output,arm,all_x[demo_mask],settings['device'],demo=True),rtol=0,atol=0)
            if state_digest(model)!=frozen_hash or any(parameter.requires_grad for parameter in model.parameters()):
                raise ValueError('Frozen encoder changed during classifier fit/evaluation')
        np.savez_compressed(output/'embeddings.npz',sample_id=metadata.sample_id.to_numpy(dtype=str),**encoded)
        write_json(output/'metrics.json', result)
        pd.DataFrame(tables).to_csv(output/'comparison.csv',index=False)
        paired = [{'partition':part,'n':result[part]['random_patch_lr']['n'],
            'delta_log_loss_random_minus_masked':result[part]['random_patch_lr']['log_loss']-result[part]['masked_patch_lr']['log_loss']}
            for part in result]
        pd.DataFrame(paired).to_csv(output/'paired_comparison.csv',index=False)
        write_json(output/'fit_manifest.json',{'class_order':LABELS,'pretraining_uses_human_labels':False,
            'pretraining_fit_ids':unlabeled.sample_id.tolist(),'input_scaler_fit_ids':unlabeled.sample_id.tolist(),
            'training_cutoff_ms':cutoff,'max_unlabeled_end_ms':int(unlabeled.decision_time_ms.max()),
            'evaluation_fit_ids':known.loc[train,'sample_id'].tolist(),'head_scaler_fit_ids':known.loc[train,'sample_id'].tolist(),
            'demo_fit_ids':known.sample_id.tolist(),'initial_encoder_sha256':initial_hash,'masked_encoder_sha256':trained_hash,
            'encoder_parameters':sum(parameter.numel() for parameter in random_encoder.parameters()),
            'encoder_frozen_for_both_heads':True,'input_scaler_same_for_both_arms':True,
            'checkpoint_selection':'final_fixed_pretraining_epoch_no_validation_selection',
            'pretrain_epochs':settings['pretrain_epochs'],'seed':settings['seed'],'independent_final_evaluation':False,
            'missing_classes_in_training':[label for label in LABELS if label not in seen],
            'missing_class_probability_policy':'zero; identical to earlier baselines',
            'primary_comparison':'random_patch_lr versus masked_patch_lr; same initialization/scalers/head; pretraining differs'})
        source_root = Path(__file__).resolve().parents[2]
        names = ['src/cpf/pattern_ssl.py','src/cpf/pattern_ssl_data.py','src/cpf/patchtst.py',
            'src/cpf/pattern_deep.py','src/cpf/patterns.py','src/cpf/data.py','scripts/prepare_pattern_review.py']
        write_json(output/'source_hashes.json',{name:sha256((source_root/name).read_bytes()) for name in names})
        write_json(output/'environment.json',{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,
            'pandas':pd.__version__,'scikit_learn':sklearn.__version__,'cuda_build':torch.version.cuda,
            'device':settings['device'],'gpu_name':torch.cuda.get_device_name() if settings['device']=='cuda' else None,
            'deterministic_algorithms':True,'attention_backend':'math'})
        write_json(output/'smoke_checks.json',{'status':'passed','unlabeled_windows':len(unlabeled),
            'unlabeled_cutoff_respected':True,'paired_initialization_identical':True,
            'masked_encoder_weights_changed':True,'random_encoder_weights_unchanged':True,
            'encoders_frozen_during_head_fit':True,'serialized_predictions_replayed_exactly':True,
            'known_label_count':len(known),'demo_predictions_per_arm':int(demo_mask.sum())})
        (output/'结果说明.md').write_text('# PatchTST自监督表示工程对照\n\n'
            '预训练只使用人工训练截止前的未标注OHLCV，固定最终轮次，不用形态标签或验证集选轮。'
            '随机组和掩码预训练组初始编码器、输入标准化、冻结方式及LR分类器相同。'
            '分类器和表示标准化仅拟合12条训练标签；另用全部20条拟合演示分类器。'
            '训练段缺头肩底，现有4条评价只用于流程诊断。演示预测不是时间外推成绩或交易回测。\n\n'
            +pd.DataFrame(tables).to_string(index=False)+'\n\n正的random-minus-masked log loss差值支持预训练组；小样本不提供确定效果结论。\n')
        write_json(output/'status.json',{'status':'completed','task':'human_pattern_masked_representation_smoke'})
        print(f'Completed pattern SSL smoke: {output}',flush=True)
        return output
    except Exception as error:
        write_json(output/'status.json',{'status':'failed','error':str(error)})
        raise
