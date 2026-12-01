"""Small, CPU-only named-pattern smoke run; no trading or annotation mutations."""
import json
import pickle
import platform
import re
import runpy
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import sha256
from .experiment import write_json

LABELS = ['head_shoulders_top', 'head_shoulders_bottom', 'double_top', 'double_bottom', 'other']


def read_sample_csv(path):
    """Sample IDs are identifiers, including when a subset contains only digits."""
    return pd.read_csv(path, dtype={'sample_id': str})


def annotation_tools():
    # Reuse the existing format validator; the labeling UI itself is unchanged.
    return runpy.run_path(str(Path(__file__).resolve().parents[2] / 'scripts/prepare_pattern_review.py'))


def features(samples):
    """OHLCV only: no human anchors, status, IDs, dates or proposal metadata."""
    output = []
    for sample in samples:
        bars = np.asarray(sample['bars'], dtype=np.float64)
        if bars.shape != (96, 5) or not np.isfinite(bars).all() or (bars[:, :4] <= 0).any() or (bars[:, 4] < 0).any():
            raise ValueError('Expected finite positive 96x5 OHLCV with nonnegative volume')
        if ((bars[:, 1] < bars[:, [0, 3]].max(axis=1)) | (bars[:, 2] > bars[:, [0, 3]].min(axis=1))).any():
            raise ValueError('Invalid OHLC price bounds')
        price = np.log(bars[:, :4] / bars[0, 3])
        scale = max(float(np.std(price[:, 3])), 1e-8)
        volume = np.log1p(bars[:, 4] / max(float(bars[:, 4].mean()), 1e-8))
        output.append(np.column_stack([price / scale, volume]).reshape(-1))
    if not output:
        raise ValueError('No input windows')
    return np.asarray(output)


def load_dataset(config, root):
    for key in ('bundle_path', 'annotations_path'):
        path = Path(config[key])
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Use project-relative frozen data paths')
    bundle = json.loads((root / config['bundle_path']).read_text())
    raw = (root / config['annotations_path']).read_bytes()
    if bundle['bundle_sha256'] != config['expected_bundle_sha256'] or sha256(raw) != config['expected_annotations_sha256']:
        raise ValueError('Frozen annotation data identity changed')
    tools = annotation_tools()
    tools['validate_answers'](bundle, json.loads(raw))
    samples = bundle['samples']
    if len({s['sample_id'] for s in samples}) != len(samples):
        raise ValueError('Duplicate input identity')
    ordered = sorted(samples, key=lambda s: s['decision_time_ms'])
    for sample in ordered:
        if sample['decision_time_ms'] - sample['input_start_ms'] != 96*300000:
            raise ValueError('Input window is not eight completed hours')
    if any(a['decision_time_ms'] > b['input_start_ms'] for a, b in zip(ordered, ordered[1:])):
        raise ValueError('Overlapping historical windows are not allowed in this smoke split')
    annotation = {r['sample_id']: r for r in json.loads(raw)['annotations']}
    metadata = pd.DataFrame([{'sample_id':s['sample_id'], 'symbol':s['symbol'],
        'input_start_ms':s['input_start_ms'], 'decision_time_ms':s['decision_time_ms'],
        'label':annotation.get(s['sample_id'], {}).get('pattern_label', 'unannotated')}
        for s in ordered])
    usable = metadata.label.isin(LABELS)
    fit = metadata.loc[usable].copy().reset_index(drop=True)
    train_end = int(len(fit)*config['train_fraction'])
    val_end = train_end + int(len(fit)*config['validation_fraction'])
    if train_end < 2 or not train_end < val_end < len(fit):
        raise ValueError('Need nonempty chronological train/validation/smoke_eval sets')
    fit['partition'] = ['train']*train_end + ['validation']*(val_end-train_end) + ['smoke_eval']*(len(fit)-val_end)
    x = features(ordered)
    return bundle, metadata, fit, x, x[usable.to_numpy()]


def fit_models(x, y, config):
    if len(np.unique(y)) < 2:
        raise ValueError('Supervised training needs at least two observed classes')
    if not 1 <= config['pca_components'] < min(x.shape):
        raise ValueError('PCA dimension must be smaller than the training sample/feature counts')
    lr = lambda: LogisticRegression(C=config['logistic_C'], max_iter=2000, random_state=config['seed'])
    models = {
        'prior': DummyClassifier(strategy='prior'),
        'seq_lr': make_pipeline(StandardScaler(), lr()),
        'pca_lr': make_pipeline(StandardScaler(), PCA(n_components=config['pca_components'], svd_solver='full'), lr()),
    }
    for model in models.values():
        model.fit(x, y)
    return models


def probabilities(model, x):
    p = np.zeros((len(x), len(LABELS)))
    raw = model.predict_proba(x)
    for column, label in enumerate(model.classes_):
        p[:, LABELS.index(label)] = raw[:, column]
    return p


def metrics(y, p, observed):
    predicted = np.asarray(LABELS)[p.argmax(axis=1)]
    # sklearn log_loss uses alphabetic string-label order, unlike our documented column order.
    order = [LABELS.index(label) for label in sorted(LABELS)]
    return {'n':len(y), 'accuracy':float(accuracy_score(y, predicted)),
            'macro_f1_all_five_labels':float(f1_score(y, predicted, labels=LABELS, average='macro', zero_division=0)),
            'log_loss':float(log_loss(y, p[:, order], labels=sorted(LABELS))),
            'unknown_to_training_count':int(sum(label not in observed for label in y)),
            'per_class':classification_report(y, predicted, labels=LABELS, output_dict=True, zero_division=0),
            'confusion_matrix':confusion_matrix(y, predicted, labels=LABELS).tolist()}


def prediction_frame(metadata, p, fit_ids, max_fit_time):
    frame = metadata[['sample_id', 'symbol', 'decision_time_ms']].copy()
    frame['decision_time_utc'] = pd.to_datetime(frame.decision_time_ms, unit='ms', utc=True).astype(str)
    frame['prediction'] = np.asarray(LABELS)[p.argmax(axis=1)]
    frame['max_probability'] = p.max(axis=1)
    frame['used_for_this_model_fit'] = frame.sample_id.isin(fit_ids)
    frame['after_latest_fit_window'] = frame.decision_time_ms.gt(max_fit_time)
    frame[['p_'+label for label in LABELS]] = p
    return frame


def predict(run_dir, input_path, root):
    run_dir = Path(run_dir).resolve()
    if not run_dir.is_relative_to((root / 'artifacts').resolve()):
        raise ValueError('Use a local model from this project artifacts directory')
    if json.loads((run_dir / 'status.json').read_text())['status'] != 'completed':
        raise ValueError('A completed pattern run is required')
    bundle = json.loads(Path(input_path).read_text())
    if annotation_tools()['bundle_digest'](bundle) != bundle['bundle_sha256']:
        raise ValueError('Input bundle was modified')
    with (run_dir / 'demo_model.pkl').open('rb') as stream:
        saved = pickle.load(stream)
    if saved['labels'] != LABELS:
        raise ValueError('Model class order differs')
    if saved.get('feature_version') != 'ohlcv_window_v1':
        raise ValueError('Use a model with the current named-pattern feature version')
    p = probabilities(saved['model'], features(bundle['samples']))
    frame = prediction_frame(pd.DataFrame(bundle['samples']), p, saved['fit_ids'], saved['max_fit_decision_time_ms'])
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
    destination = run_dir / f'inference_{stamp}.csv'
    frame.to_csv(destination, index=False)
    write_json(destination.with_suffix('.json'), {'model_sha256':sha256((run_dir / 'demo_model.pkl').read_bytes()),
        'bundle_sha256':bundle['bundle_sha256'], 'rows':len(frame), 'class_order':LABELS,
        'rows_previously_used_for_fit':int(frame.used_for_this_model_fit.sum()),
        'purpose':'demo_only_not_backtest_or_accuracy_evaluation'})
    print(f'Predicted {len(frame)} windows: {destination}')
    return frame, destination


def run(config, root):
    if (not re.fullmatch(r'[A-Za-z0-9_-]+', config['protocol_id']) or config['labels'] != LABELS
            or config['main_model'] != 'seq_lr' or config['uncertain_policy'] != 'exclude_from_supervised_fit_and_metrics'
            or config['purpose'] != 'engineering_smoke_only_not_independent_research_evaluation'
            or not 0 < config['train_fraction'] < 1 or not 0 < config['validation_fraction'] < 1
            or config['train_fraction'] + config['validation_fraction'] >= 1 or config['logistic_C'] <= 0):
        raise ValueError('Invalid named-pattern smoke settings')
    bundle, metadata, fit, all_x, x = load_dataset(config, root)
    run_id = config['protocol_id']+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    output = root / 'artifacts' / run_id
    output.mkdir(parents=True)
    write_json(output / 'status.json', {'status':'running'})
    try:
        write_json(output / 'config.json', config)
        write_json(output / 'samples.json', bundle)
        (output / 'annotations.json').write_bytes((root / config['annotations_path']).read_bytes())
        fit.to_csv(output / 'dataset.csv', index=False)
        metadata.loc[~metadata.label.isin(LABELS)].to_csv(output / 'inference_only.csv', index=False)
        np.savez_compressed(output / 'features.npz', sample_id=metadata.sample_id.to_numpy(dtype=str), x=all_x)
        train = fit.partition.eq('train').to_numpy()
        y = fit.label.to_numpy()
        models = fit_models(x[train], y[train], config)
        trained_labels = sorted(set(y[train]))
        missing = [label for label in LABELS if label not in trained_labels]
        fit_ids = fit.loc[train, 'sample_id'].tolist()
        max_fit_time = int(fit.loc[train, 'decision_time_ms'].max())
        manifest = {'purpose':config['purpose'], 'class_order':LABELS,
            'counts':metadata.label.value_counts().to_dict(), 'partition_counts':fit.partition.value_counts().to_dict(),
            'partition_class_counts':{part:group.label.value_counts().to_dict() for part, group in fit.groupby('partition')},
            'evaluation_fit_ids':fit_ids, 'pca_fit_ids':fit_ids, 'pca_uses_labels':False,
            'missing_classes_in_training':missing, 'missing_class_probability_policy':'zero; log_loss clips internally',
            'main_model_fixed_before_evaluation':'seq_lr', 'hyperparameter_search':False,
            'human_anchors_and_status_used_as_features':False, 'feature_columns':'96 x normalized OHLCV flattened',
            'normalization':'per-window log OHLC relative to first close, divided by window close-log std; log1p volume/mean',
            'independent_final_holdout':False, 'demo_refit_partition':'all known labels in current frozen data',
            'demo_fit_ids':fit.sample_id.tolist(), 'demo_fit_n':len(fit), 'trading_evaluation_performed':False}
        write_json(output / 'fit_manifest.json', manifest)
        write_json(output / 'environment.json', {'python':sys.version,'platform':platform.platform(),
            'numpy':np.__version__,'pandas':pd.__version__,'scikit_learn':sklearn.__version__})
        source_root = Path(__file__).resolve().parents[2]
        write_json(output / 'source_hashes.json', {str(path.relative_to(source_root)):sha256(path.read_bytes()) for path in
            (Path(__file__).resolve(), source_root/'scripts/prepare_pattern_review.py', source_root/'src/cpf/__main__.py')})
        with (output / 'evaluation_models.pkl').open('wb') as stream:
            pickle.dump({'models':models,'labels':LABELS,'fit_ids':fit_ids}, stream)
        results, comparison = {}, []
        for part in ('validation', 'smoke_eval'):
            mask = fit.partition.eq(part).to_numpy()
            results[part] = {}
            for name, model in models.items():
                p = probabilities(model, x[mask])
                result = metrics(y[mask], p, trained_labels)
                results[part][name] = result
                predictions = prediction_frame(fit.loc[mask].reset_index(drop=True), p, fit_ids, max_fit_time)
                predictions['human_label'] = y[mask]
                predictions.to_csv(output / f'{part}_{name}_predictions.csv', index=False)
                pd.DataFrame(result['confusion_matrix'], index=LABELS, columns=LABELS).to_csv(output / f'{part}_{name}_confusion.csv')
                comparison.append({'partition':part, 'model':name, **{k:result[k] for k in
                    ('n','accuracy','macro_f1_all_five_labels','log_loss','unknown_to_training_count')}})
        write_json(output / 'metrics.json', results)
        pd.DataFrame(comparison).to_csv(output / 'comparison.csv', index=False)
        # A separate model completes the demo; its training rows are never scored as holdout.
        demo = make_pipeline(StandardScaler(), LogisticRegression(C=config['logistic_C'], max_iter=2000, random_state=config['seed']))
        demo.fit(x, y)
        with (output / 'demo_model.pkl').open('wb') as stream:
            pickle.dump({'model':demo,'labels':LABELS,'fit_ids':fit.sample_id.tolist(),
                'feature_version':'ohlcv_window_v1','max_fit_decision_time_ms':int(fit.decision_time_ms.max())}, stream)
        with (output / 'demo_model.pkl').open('rb') as stream:
            restored = pickle.load(stream)
        replay = probabilities(restored['model'], all_x)
        np.testing.assert_allclose(replay, probabilities(demo, all_x), rtol=0, atol=0)
        unseen = ~metadata.sample_id.isin(fit.sample_id)
        demo_frame = prediction_frame(metadata.loc[unseen].reset_index(drop=True), replay[unseen], fit.sample_id,
                                      int(fit.decision_time_ms.max()))
        demo_frame['annotation_state'] = metadata.loc[unseen, 'label'].to_numpy()
        demo_frame.to_csv(output / 'demo_predictions.csv', index=False)
        write_json(output / 'smoke_checks.json', {'status':'passed', 'frozen_annotations_valid':True,
            'chronological_nonoverlap_split':True, 'scaler_and_pca_fit_on_training_only':True,
            'serialized_model_predictions_exactly_replayed':True,'demo_predictions_exclude_demo_training_rows':True,
            'known_labels':len(fit), 'demo_prediction_count':len(demo_frame)})
        table = pd.DataFrame(comparison).to_string(index=False, float_format=lambda value:f'{value:.4f}')
        report = '\n'.join(['# 形态识别工程冒烟实验', '',
            f'已读取{len(metadata)}个窗口、{int(metadata.label.ne("unannotated").sum())}条人工记录；{len(fit)}条有明确类别用于流程验证，{int(metadata.label.eq("uncertain").sum())}条不确定不参与监督拟合／评分。',
            '只使用原始OHLCV；人工点位、突破状态、候选来源及日期不作为输入。', '',
            '先按时间排序切分为训练／验证／smoke_eval，再拟合标准化与PCA。参数预先固定，不用小评价集挑参。',
            f'切分数量：{manifest["partition_counts"]}。训练缺失类别：{missing}。',
            '这些图已经用于标注规则校准，且样本极少，下面分数仅检查程序，不是独立测试成绩或可交易证明。', '',
            '```text', table, '```', '',
            'prior是训练类别先验；seq_lr是完整价格序列的逻辑回归；pca_lr先仅用训练数据做无监督PCA，再做监督分类。',
            'macro-F1固定按全部五类计算，缺失类记0；未知类别概率为0，log loss由scikit-learn裁剪后计算。', '',
            f'另用全部{len(fit)}条明确标签拟合固定seq_lr演示模型，保存后重新加载，对{len(demo_frame)}个未参加该拟合的窗口输出预测；',
            '其中包含未标注窗口及不确定窗口，没有对应真值时不计算准确率。demo_model.pkl不能拿来回测同一批已参与拟合的数据。', '',
            '未参与拟合也不代表时间外推：演示模型用到了整批20条标签，可能晚于部分演示窗口。after_latest_fit_window仅记录窗口是否晚于全部拟合窗口；这些演示结果均不用于历史交易回测或独立准确率评价。', '',
            '结果：comparison.csv、metrics.json、混淆矩阵、逐样本概率、demo_predictions.csv；来源：config.json、fit_manifest.json、source_hashes.json。',
            '本轮没有扩充或修改标注，没有GPU任务、交易回测或收益预测。旧价格实验的0分钟延迟设置保持原样。', ''])
        (output / '结果说明.md').write_text(report)
        write_json(output / 'status.json', {'status':'completed','run_id':run_id,'task':'named_pattern_engineering_smoke'})
        report_run(output)
        return output
    except Exception as error:
        write_json(output / 'status.json', {'status':'failed','error':str(error)})
        raise


def report_run(output):
    output = Path(output)
    if json.loads((output / 'status.json').read_text())['status'] != 'completed':
        raise ValueError('Pattern run did not complete')
    print(f'工程冒烟结果，不是论文最终评价。结果目录：{output}')
    print(pd.read_csv(output / 'comparison.csv').to_string(index=False))
    print('可加载 demo_model.pkl 做演示预测；查看 结果说明.md 与 fit_manifest.json。')
