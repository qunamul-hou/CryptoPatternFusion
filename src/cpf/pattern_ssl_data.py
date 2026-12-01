"""Freeze label-free, completed OHLCV windows before the human training cutoff."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import five_minute_bars, load, sha256
from .experiment import write_json
from .patterns import features, load_dataset, read_sample_csv


def project_path(root, name):
    path = Path(name)
    if path.is_absolute() or '..' in path.parts or not (root/path).resolve().is_relative_to(root.resolve()):
        raise ValueError('Use project-relative input and output paths')
    return root/path


def training_identity(known):
    train = known.loc[known.partition.eq('train')]
    return int(train.decision_time_ms.max()), sha256('\n'.join(train.sample_id).encode())


def prepare(settings, root):
    config = json.loads(project_path(root, settings['pattern_config']).read_text())
    _, metadata, known, _, _ = load_dataset(config, root)
    cutoff, train_ids_hash = training_identity(known)
    symbols = metadata.symbol.unique()
    if len(symbols) != 1:
        raise ValueError('Prepare one symbol at a time')
    step = settings['unlabeled_stride_bars']
    if type(step) is not int or step < 1:
        raise ValueError('Unlabeled stride must be a positive integer')
    start = pd.Timestamp(settings['unlabeled_start_utc'], tz='UTC')
    end = pd.Timestamp(cutoff, unit='ms', tz='UTC')
    if start >= end or start.value//1_000_000 % 300000:
        raise ValueError('Invalid unlabeled start or cutoff')
    original = json.loads(project_path(root, settings['raw_manifest_path']).read_text())
    months = pd.period_range(start.tz_localize(None), end.tz_localize(None)-pd.Timedelta(milliseconds=1), freq='M')
    selected = []
    for month in months:
        for kind in ('klines', 'fundingRate'):
            stem = f'{symbols[0]}-1m-{month}' if kind=='klines' else f'{symbols[0]}-fundingRate-{month}'
            matches = [item for item in original['objects'] if Path(item['path']).name==stem+'.zip' and item['kind']==kind]
            if len(matches) != 1:
                raise ValueError(f'Missing unique cached archive: {stem}')
            project_path(root, matches[0]['path'])
            selected.append(matches[0])
    request = {'symbol':str(symbols[0]), 'start':start.strftime('%Y-%m-%dT%H:%M:%S'), 'end':end.strftime('%Y-%m-%dT%H:%M:%S')}
    # Reuse archive/time/quality validation; funding is checked but never a model input.
    minutes, _, quality = load(request, root, {'request':request, 'objects':selected})
    bars = five_minute_bars(minutes)
    windows, rows = [], []
    skipped = 0
    for index in range(95, len(bars), step):
        block = bars.iloc[index-95:index+1]
        values = block.to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            skipped += 1
            continue
        decision = int(block.index[-1]); begin = decision-96*300000
        if begin < start.value//1_000_000 or decision > cutoff:
            raise ValueError('Unlabeled window crosses its time boundary')
        sample_id = sha256(f'{symbols[0]}:{begin}:{decision}'.encode())[:24]
        rows.append({'sample_id':sample_id, 'symbol':str(symbols[0]), 'input_start_ms':begin, 'decision_time_ms':decision})
        windows.append(values)
    if not windows:
        raise ValueError('No complete historical windows for pretraining')
    destination = project_path(root, settings['unlabeled_data_dir'])
    identity = {'schema_version':'cpf.unlabeled_ohlcv.v1', 'symbol':str(symbols[0]),
        'start_utc':start.isoformat(), 'training_cutoff_ms':cutoff, 'training_cutoff_utc':end.isoformat(),
        'human_training_ids_sha256':train_ids_hash, 'context_bars':96, 'bar_interval_ms':300000,
        'stride_bars':step, 'window_count':len(rows), 'skipped_incomplete_windows':skipped,
        'max_window_end_ms':max(row['decision_time_ms'] for row in rows),
        'raw_archives':selected, 'raw_manifest_sha256':sha256(project_path(root, settings['raw_manifest_path']).read_bytes()),
        'missing_minutes':quality['missing_minutes'], 'human_labels_included':False,
        'preparation_source_sha256':sha256(Path(__file__).resolve().read_bytes())}
    if (destination/'manifest.json').exists():
        old = json.loads((destination/'manifest.json').read_text())
        if any(old.get(key)!=value for key,value in identity.items()):
            raise ValueError('Frozen unlabeled data identity changed; use a new data directory/version')
        load_unlabeled(settings, root, known)
        return destination
    destination.mkdir(parents=True, exist_ok=False)
    table = pd.DataFrame(rows)
    table.to_csv(destination/'windows.csv', index=False)
    np.savez_compressed(destination/'windows.npz', bars=np.asarray(windows),
        sample_id=table.sample_id.to_numpy(dtype=str), input_start_ms=table.input_start_ms.to_numpy(dtype=np.int64),
        decision_time_ms=table.decision_time_ms.to_numpy(dtype=np.int64))
    identity['files_sha256'] = {name:sha256((destination/name).read_bytes()) for name in ('windows.npz','windows.csv')}
    write_json(destination/'manifest.json', identity)
    load_unlabeled(settings, root, known)
    print(f'Prepared label-free windows: {len(rows)}; end <= {end.isoformat()}; {destination}')
    return destination


def load_unlabeled(settings, root, known):
    folder = project_path(root, settings['unlabeled_data_dir'])
    manifest = json.loads((folder/'manifest.json').read_text())
    cutoff, train_ids_hash = training_identity(known)
    if (manifest['schema_version']!='cpf.unlabeled_ohlcv.v1' or manifest['human_labels_included'] is not False
            or manifest['training_cutoff_ms']!=cutoff or manifest['human_training_ids_sha256']!=train_ids_hash
            or manifest['context_bars']!=96 or manifest['bar_interval_ms']!=300000
            or manifest['stride_bars']!=settings['unlabeled_stride_bars']):
        raise ValueError('Unlabeled data protocol/training cutoff differs')
    for name in ('windows.npz','windows.csv'):
        if sha256((folder/name).read_bytes())!=manifest['files_sha256'][name]:
            raise ValueError('Frozen unlabeled input checksum mismatch')
    table = read_sample_csv(folder/'windows.csv')
    if list(table.columns)!=['sample_id','symbol','input_start_ms','decision_time_ms']:
        raise ValueError('Unlabeled metadata must not contain labels or extra fields')
    with np.load(folder/'windows.npz', allow_pickle=False) as data:
        if set(data.files)!={'bars','sample_id','input_start_ms','decision_time_ms'}:
            raise ValueError('Unlabeled arrays must not contain labels or extra fields')
        values = data['bars']
        for name in ('sample_id','input_start_ms','decision_time_ms'):
            np.testing.assert_array_equal(data[name], table[name].to_numpy())
    start_ms = pd.Timestamp(manifest['start_utc']).value//1_000_000
    if (len(table)!=manifest['window_count'] or table.empty or not table.sample_id.is_unique
            or not table.decision_time_ms.is_monotonic_increasing or not table.decision_time_ms.is_unique
            or set(table.symbol)!={manifest['symbol']} or set(known.symbol)!={manifest['symbol']}
            or values.shape!=(len(table),96,5)
            or (table.input_start_ms < start_ms).any() or (table.decision_time_ms > cutoff).any()
            or not (table.decision_time_ms-table.input_start_ms).eq(96*300000).all()
            or manifest['max_window_end_ms']!=int(table.decision_time_ms.max())):
        raise ValueError('Invalid unlabeled windows or temporal leakage past training cutoff')
    expected_ids = [sha256(f'{r.symbol}:{r.input_start_ms}:{r.decision_time_ms}'.encode())[:24] for r in table.itertuples()]
    if table.sample_id.tolist()!=expected_ids:
        raise ValueError('Unlabeled sample identity differs from time coordinates')
    # Deliberately reuse exactly the original per-window OHLCV normalization.
    x = features([{'bars':window} for window in values])
    return manifest, table, x
