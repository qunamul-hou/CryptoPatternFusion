"""Tiny supervised TCN/PatchTST runs on the same frozen human pattern protocol."""
import json
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .deep import TCN
import torch
from torch.nn import functional as F

from .data import sha256
from .experiment import write_json
from .patterns import LABELS, load_dataset, metrics, prediction_frame, read_sample_csv


def model_parameters(settings):
    architecture = settings.get('architecture', 'tcn')
    if architecture == 'tcn':
        names = ('channels', 'dropout')
    elif architecture == 'patchtst':
        names = ('patch_len', 'stride', 'd_model', 'n_heads', 'n_layers', 'd_ff', 'dropout')
    else:
        raise ValueError('Use tcn or patchtst architecture')
    return {name: settings[name] for name in names}


def make_model(settings, classes):
    parameters = model_parameters(settings)
    if settings.get('architecture', 'tcn') == 'tcn':
        return TCN(classes=classes, **parameters)
    from .patchtst import PatchTST
    return PatchTST(classes=classes, **parameters)


def restore(path, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved['labels'] != LABELS or saved['feature_version'] != 'ohlcv_window_v1':
        raise ValueError('Pattern checkpoint label/feature version differs')
    # Original TCN checkpoints have no architecture field and remain loadable.
    model = make_model(saved, len(saved['model_labels'])).to(device)
    model.load_state_dict(saved['state_dict'])
    return model, saved


def tensor(x, mean, scale, device):
    values = ((x-np.asarray(mean))/np.asarray(scale)).reshape(-1,96,5).transpose(0,2,1)
    return torch.as_tensor(np.ascontiguousarray(values), dtype=torch.float32, device=device)


def probabilities(model, x, saved, device):
    model.eval()
    with torch.inference_mode():
        raw = model(tensor(x,saved['scaler_mean'],saved['scaler_scale'],device)).softmax(dim=1).double().cpu().numpy()
    raw /= raw.sum(axis=1,keepdims=True)
    p = np.zeros((len(x),len(LABELS)))
    for i,label in enumerate(saved['model_labels']):
        p[:,LABELS.index(label)] = raw[:,i]
    return p


def fit(x, y, metadata, settings, epochs, path, validation=None):
    torch.manual_seed(settings['seed'])
    classes = [label for label in LABELS if label in set(y)]
    if len(classes)<2:
        raise ValueError('Pattern training needs at least two observed classes')
    scaler = StandardScaler().fit(x)
    architecture = settings.get('architecture', 'tcn')
    saved = {'labels':LABELS,'model_labels':classes,'feature_version':'ohlcv_window_v1',
        'architecture':architecture,**model_parameters(settings),
        'scaler_mean':scaler.mean_.tolist(),'scaler_scale':scaler.scale_.tolist(),
        'fit_ids':metadata.sample_id.tolist(),'max_fit_decision_time_ms':int(metadata.decision_time_ms.max())}
    model = make_model(settings,len(classes)).to(settings['device'])
    values = tensor(x,scaler.mean_,scaler.scale_,settings['device'])
    target = torch.tensor([classes.index(label) for label in y],device=settings['device'])
    optimizer = torch.optim.AdamW(model.parameters(),lr=settings['learning_rate'],weight_decay=settings['weight_decay'])
    best,history = float('inf'),[]
    # ponytail: full-batch for 12/20 windows; use a DataLoader when the fixed dataset grows.
    for epoch in range(1,epochs+1):
        model.train();optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(values),target)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite pattern training loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
        score = metrics(validation[1],probabilities(model,validation[0],saved,settings['device']),classes)['log_loss'] if validation is not None else None
        history.append({'epoch':epoch,'train_cross_entropy':float(loss.detach().cpu()),'validation_log_loss':score})
        if (validation is not None and score<best) or (validation is None and epoch==epochs):
            best = score if score is not None else best
            torch.save({**saved,'epoch':epoch,'state_dict':model.state_dict()},path)
        print(f'{architecture.upper()} epoch={epoch}/{epochs} train={float(loss.detach().cpu()):.6f} validation={score}',flush=True)
    restored,checkpoint = restore(path,settings['device'])
    return restored,checkpoint,history


def run(settings,root):
    architecture = settings.get('architecture', 'tcn')
    parameters = model_parameters(settings)
    if (not re.fullmatch(r'[A-Za-z0-9_-]+',settings['run_name']) or settings['device'] not in ('cuda','cpu')
            or type(settings['epochs']) is not int or settings['epochs']<1
            or any(type(value) is not int or value<1 for key,value in parameters.items() if key!='dropout')
            or not 0<=settings['dropout']<1
            or not np.isfinite(settings['learning_rate']) or settings['learning_rate']<=0
            or not np.isfinite(settings['weight_decay']) or settings['weight_decay']<0
            or type(settings['seed']) is not int or not 0<=settings['seed']<2**32):
        raise ValueError('Invalid pattern deep settings')
    path_keys = ['pattern_config','cpu_baseline_run']
    if architecture == 'patchtst':
        path_keys.append('tcn_baseline_run')
    for key in path_keys:
        path = Path(settings[key])
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Use project-relative input paths')
    if settings['device']=='cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable; run on the configured cloud GPU')
    config = json.loads((root/settings['pattern_config']).read_text())
    bundle,metadata,known,all_x,x = load_dataset(config,root)
    baseline = root/settings['cpu_baseline_run']
    if json.loads((baseline/'status.json').read_text())['status']!='completed' or json.loads((baseline/'config.json').read_text())!=config:
        raise ValueError('A completed matching CPU smoke baseline is required')
    frozen = read_sample_csv(baseline/'dataset.csv')
    pd.testing.assert_frame_equal(frozen,known.reset_index(drop=True))
    frozen_x = np.load(baseline/'features.npz')
    np.testing.assert_array_equal(frozen_x['sample_id'],metadata.sample_id.to_numpy(dtype=str))
    # Identical inputs can differ in the last float64 bits across macOS/Linux math libraries.
    np.testing.assert_allclose(frozen_x['x'],all_x,rtol=1e-12,atol=1e-12)
    references = {'prior':baseline,'seq_lr':baseline,'pca_lr':baseline}
    if architecture == 'patchtst':
        tcn = root/settings['tcn_baseline_run']
        if (json.loads((tcn/'status.json').read_text())['status']!='completed'
                or json.loads((tcn/'config.json').read_text())!=config):
            raise ValueError('A completed matching TCN baseline is required')
        pd.testing.assert_frame_equal(read_sample_csv(tcn/'dataset.csv'),known.reset_index(drop=True))
        tcn_settings = json.loads((tcn/'settings.json').read_text())
        if tcn_settings.get('architecture','tcn')!='tcn' or any(tcn_settings[key]!=settings[key] for key in
                ('epochs','dropout','learning_rate','weight_decay','seed','device')):
            raise ValueError('TCN and PatchTST fixed training budgets/settings differ')
        expected_ids = known.loc[known.partition.eq('train'),'sample_id'].tolist()
        tcn_manifest = json.loads((tcn/'fit_manifest.json').read_text())
        if tcn_manifest['evaluation_fit_ids']!=expected_ids or tcn_manifest['scaler_fit_ids']!=expected_ids:
            raise ValueError('TCN baseline fitted different samples')
        references['tcn'] = tcn
        # Math attention avoids nondeterministic CUDA attention backends in this tiny run.
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.set_num_threads(2)
    output = root/'artifacts'/(settings['run_name']+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8])
    output.mkdir(parents=True);write_json(output/'status.json',{'status':'running'})
    try:
        write_json(output/'settings.json',settings);write_json(output/'config.json',config)
        reference_files = ('config.json','status.json','dataset.csv')
        write_json(output/'baseline_manifest.json',{
            name:{'run_dir':str(path.relative_to(root)), 'files_sha256':{
                filename:sha256((path/filename).read_bytes()) for filename in reference_files+
                    tuple(f'{part}_{name}_predictions.csv' for part in ('validation','smoke_eval'))}}
            for name,path in references.items()})
        write_json(output/'samples.json',bundle)
        (output/'annotations.json').write_bytes((root/config['annotations_path']).read_bytes())
        known.to_csv(output/'dataset.csv',index=False)
        train = known.partition.eq('train').to_numpy();val = known.partition.eq('validation').to_numpy();y=known.label.to_numpy()
        model,saved,history = fit(x[train],y[train],known.loc[train],settings,settings['epochs'],output/'evaluation_best.pt',(x[val],y[val]))
        write_json(output/'history.json',history)
        result={};tables=[]
        for part in ('validation','smoke_eval'):
            mask=known.partition.eq(part).to_numpy();part_data=known.loc[mask].reset_index(drop=True)
            for name,reference in references.items():
                stored=read_sample_csv(reference/f'{part}_{name}_predictions.csv')
                if not stored.sample_id.is_unique or set(stored.sample_id)!=set(part_data.sample_id):
                    raise ValueError('Baseline prediction sample IDs differ')
                stored=stored.set_index('sample_id').loc[part_data.sample_id].reset_index()
                if not np.array_equal(stored.human_label.to_numpy(),y[mask]) or stored.used_for_this_model_fit.any():
                    raise ValueError('Baseline prediction labels or fit flags differ')
                score=metrics(y[mask],stored[['p_'+label for label in LABELS]].to_numpy(),saved['model_labels'])
                if name=='tcn':
                    original=json.loads((reference/'metrics.json').read_text())[part]
                    for key in ('n','accuracy','macro_f1_all_five_labels','log_loss'):
                        if not np.isclose(original[key],score[key],rtol=1e-12,atol=1e-12):
                            raise ValueError('Frozen TCN score differs from saved probabilities')
                tables.append({'partition':part,'model':name,**{k:score[k] for k in ('n','accuracy','macro_f1_all_five_labels','log_loss')}})
            p=probabilities(model,x[mask],saved,settings['device']);score=metrics(y[mask],p,saved['model_labels']);result[part]=score
            frame=prediction_frame(part_data,p,saved['fit_ids'],saved['max_fit_decision_time_ms']);frame['human_label']=y[mask]
            frame.to_csv(output/f'{part}_{architecture}_predictions.csv',index=False)
            pd.DataFrame(score['confusion_matrix'],index=LABELS,columns=LABELS).to_csv(output/f'{part}_{architecture}_confusion.csv')
            tables.append({'partition':part,'model':architecture,**{k:score[k] for k in ('n','accuracy','macro_f1_all_five_labels','log_loss')}})
        write_json(output/'metrics.json',result);pd.DataFrame(tables).to_csv(output/'comparison.csv',index=False)
        demo,checkpoint,demo_history=fit(x,y,known,settings,saved['epoch'],output/'demo_model.pt')
        write_json(output/'demo_history.json',demo_history)
        replay,restored=restore(output/'demo_model.pt',settings['device'])
        p=probabilities(demo,all_x,checkpoint,settings['device'])
        np.testing.assert_allclose(p,probabilities(replay,all_x,restored,settings['device']),rtol=0,atol=0)
        unseen=~metadata.sample_id.isin(known.sample_id)
        frame=prediction_frame(metadata.loc[unseen].reset_index(drop=True),p[unseen],checkpoint['fit_ids'],checkpoint['max_fit_decision_time_ms'])
        frame['annotation_state']=metadata.loc[unseen,'label'].to_numpy();frame.to_csv(output/'demo_predictions.csv',index=False)
        write_json(output/'fit_manifest.json',{'class_order':LABELS,'evaluation_fit_ids':saved['fit_ids'],
            'scaler_fit_ids':saved['fit_ids'],'demo_fit_ids':checkpoint['fit_ids'],'selected_epoch':saved['epoch'],
            'selection':'validation_log_loss_only','missing_classes_in_training':[label for label in LABELS if label not in saved['model_labels']],
            'missing_class_probability_policy':'zero; identical to CPU baselines','batching':'full_batch_tiny_dataset',
            'architecture':architecture,'model_parameters':model_parameters(settings),
            'trainable_parameters':sum(parameter.numel() for parameter in model.parameters()),
            'demo_trainable_parameters':sum(parameter.numel() for parameter in demo.parameters()),
            'attention_scope':'completed_96_bar_input_window' if architecture=='patchtst' else 'causal_convolutions',
            'budget_match':'same_epochs_optimizer_lr_weight_decay_seed_dropout_and_samples; not equal parameter counts',
            'supervised_human_labels':True,'unsupervised_training':False,'independent_final_evaluation':False})
        import sklearn
        write_json(output/'environment.json',{'python':sys.version,'torch':torch.__version__,
            'numpy':np.__version__,'pandas':pd.__version__,'scikit_learn':sklearn.__version__,
            'cuda_build':torch.version.cuda,'device':settings['device'],
            'gpu_name':torch.cuda.get_device_name() if settings['device']=='cuda' else None,
            'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
            'attention_backend':'math' if architecture=='patchtst' else None})
        source_root=Path(__file__).resolve().parents[2]
        source_files = [Path(__file__).resolve(),source_root/'src/cpf/deep.py',source_root/'src/cpf/patterns.py',source_root/'scripts/prepare_pattern_review.py']
        if architecture=='patchtst':
            source_files.append(source_root/'src/cpf/patchtst.py')
        write_json(output/'source_hashes.json',{str(path.relative_to(source_root)):sha256(path.read_bytes()) for path in source_files})
        write_json(output/'smoke_checks.json',{'status':'passed','same_cpu_samples_and_features':True,
            'cpu_feature_match_tolerance':{'rtol':1e-12,'atol':1e-12},
            'checkpoint_reload_replayed_exactly':True,'known_label_count':len(known),'demo_predictions':len(frame)})
        (output/'结果说明.md').write_text(f'# 人工形态标签 {architecture.upper()} 工程冒烟\n\n沿用CPU基线的20条明确标签及12/4/4时间切分；3条不确定只用于演示预测。标准化仅拟合训练段，最佳轮次只看验证集，评价集不参与选轮。\n\n训练段缺少头肩底，输出中该类概率为0，与CPU基线一致。演示模型另用全部20条拟合，按验证选出的轮次训练，再保存、加载并输出21条预测。这些预测不是时间外推成绩或历史收益回测。\n\n这是监督分类，尚未加入深度自监督训练；原PCA无监督对照仍在比较表中。PatchTST分支直接读取冻结TCN预测，不重新训练TCN。两种深度模型保持训练预算一致，参数数量另记；本地PatchTST为分类适配版，不是原论文预测实验的精确复现。小样本仅检验流程。\n\n'+pd.DataFrame(tables).to_string(index=False)+'\n')
        write_json(output/'status.json',{'status':'completed','task':f'human_pattern_{architecture}_smoke'})
        print(f'Completed pattern {architecture.upper()} smoke: {output}')
        return output
    except Exception as error:
        write_json(output/'status.json',{'status':'failed','error':str(error)});raise
