"""Prepare blinded, historical-only pattern review; validate human JSON exports."""
import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from cpf.data import five_minute_bars, load, manifest_path, sha256, utc_ms
from cpf.experiment import write_json

SCHEMA_VERSION = 'cpf.pattern_annotations.v2'
PATTERNS = {
    'head_shoulders_top': {'display_name': '头肩顶', 'anchor_roles': ['left_shoulder', 'left_trough', 'head', 'right_trough', 'right_shoulder'],
                           'anchor_names': ['左肩顶', '谷底1', '头部顶', '谷底2', '右肩顶'], 'polarity': 1},
    'head_shoulders_bottom': {'display_name': '头肩底', 'anchor_roles': ['left_shoulder', 'left_peak', 'head', 'right_peak', 'right_shoulder'],
                              'anchor_names': ['左肩底', '反弹顶1', '头部底', '反弹顶2', '右肩底'], 'polarity': -1},
    'double_top': {'display_name': '双顶', 'anchor_roles': ['first_top', 'middle_trough', 'second_top'],
                   'anchor_names': ['顶1', '回落谷底', '顶2'], 'polarity': 1},
    'double_bottom': {'display_name': '双底', 'anchor_roles': ['first_bottom', 'middle_peak', 'second_bottom'],
                      'anchor_names': ['底1', '反弹顶', '底2'], 'polarity': -1},
}
LEGACY_LABELS = ['head_shoulders_top', 'double_bottom', 'other', 'uncertain']


def bundle_digest(bundle):
    content = {k: bundle[k] for k in ('protocol_id', 'definition_version', 'samples', 'status_rule')}
    if 'schema_version' in bundle:
        for key in ('schema_version', 'label_definitions', 'bar_columns', 'bar_interval_ms', 'context_bars',
                    'geometry_basis', 'source_partition', 'labels'):
            content[key] = bundle[key]
    return sha256(json.dumps(content, sort_keys=True, separators=(',', ':')).encode())


def candidates(window, rules, labels=PATTERNS):
    """Heuristic proposals only. Never convert these suggestions to human labels."""
    close = window[:, 3]
    previous = np.r_[window[0, 0], close[:-1]]
    tr = np.maximum(window[:, 1] - window[:, 2],
                    np.maximum(abs(window[:, 1] - previous), abs(window[:, 2] - previous)))
    atr = float(tr[-rules['atr_bars']:].mean())
    if not np.isfinite(window).all() or atr <= 0:
        return {}
    extrema = []
    confirm = rules['pivot_confirm_bars']
    for kind in (1, -1):
        points, _ = find_peaks(kind * close, distance=rules['pivot_distance'],
                              prominence=rules['prominence_atr'] * atr)
        for point in points:
            if confirm <= point < len(close) - confirm:
                if kind * close[point] >= np.max(kind * close[point-confirm:point+confirm+1]):
                    extrema.append((int(point), kind))
    alternating = []
    for point in sorted(extrema):
        if alternating and point[1] == alternating[-1][1]:
            if point[1] * close[point[0]] > point[1] * close[alternating[-1][0]]:
                alternating[-1] = point
        else:
            alternating.append(point)
    result = {}
    for name in labels:
        pattern = PATTERNS[name]
        sign = pattern['polarity']
        kinds = [sign * (-1)**i for i in range(len(pattern['anchor_roles']))]
        for offset in range(len(alternating) - len(kinds) + 1):
            segment = alternating[offset:offset + len(kinds)]
            if [p[1] for p in segment] != kinds:
                continue
            indices = [p[0] for p in segment]
            first, last = indices[0], indices[-1]
            if not rules['minimum_span_bars'] <= last - first <= rules['maximum_span_bars']:
                continue
            if len(close) - 1 - last > rules['maximum_last_pivot_age_bars'] or first < rules['pretrend_bars']:
                continue
            # Normalize tops/bottoms by sign; do not fabricate mirrored data samples.
            values = sign * close[indices]
            tolerance = rules['similarity_atr'] * atr
            before = sign * close[first - rules['pretrend_bars']]
            if len(kinds) == 5:
                valid = (values[2] - max(values[0], values[4]) >= rules['minimum_head_gap_atr'] * atr
                         and abs(values[0] - values[4]) <= tolerance
                         and abs(values[1] - values[3]) <= tolerance
                         and values[0] - before >= rules['pretrend_atr'] * atr)
            else:
                valid = (abs(values[0] - values[2]) <= tolerance
                         and min(values[0], values[2]) - values[1] >= rules['minimum_rebound_atr'] * atr
                         and values[0] - before >= rules['pretrend_atr'] * atr)
            if valid:
                result[name] = {'indices': indices, 'atr': atr}
    return result


def prepare(config, root):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', config['protocol_id']) or config['context_bars'] != 96:
        raise ValueError('Use a safe protocol name and 96-bar windows')
    if config['minimum_window_gap_bars'] < config['context_bars']:
        raise ValueError('Calibration source windows must not overlap')
    labels = config['labels']
    targets = [name for name in labels if name in PATTERNS]
    if not targets or len(set(labels)) != len(labels) or set(labels) != set(targets + ['other', 'uncertain']):
        raise ValueError('Only the four reversal patterns plus other/uncertain are supported')
    if config.get('schema_version') not in (None, SCHEMA_VERSION):
        raise ValueError('Unsupported annotation schema version')
    for key in ('source_config', 'source_events'):
        path = Path(config[key])
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Source paths must stay inside the project')
    source = json.loads((root / config['source_config']).read_text())
    manifest = json.loads(manifest_path(source, root).read_text())
    minutes, _, audit = load(source, root, manifest)
    bars = five_minute_bars(minutes)
    # Deliberately do not load the price-path label, exit, return or future fields.
    events = pd.read_csv(root / config['source_events'], usecols=['symbol', 'decision_time_ms', 'partition'])
    events = events[events.partition == config['calibration_partition']].sort_values('decision_time_ms')
    if config['calibration_partition'] != 'train' or not events.symbol.eq(source['symbol']).all():
        raise ValueError('Calibration may only use this asset and the original training partition')
    windows, proposed, pools = {}, {}, {name: [] for name in targets + ['random']}
    for event in events.itertuples(index=False):
        decision = int(event.decision_time_ms)
        if not utc_ms(source['start']) <= decision < utc_ms(source['end']):
            continue
        end = int(bars.index.get_indexer([decision])[0])
        if end < 95:
            continue
        frame = bars.iloc[end-95:end+1]
        values = frame[['open', 'high', 'low', 'close', 'volume']].to_numpy()
        if len(frame) != 96 or not np.isfinite(values).all():
            continue
        if not np.array_equal(frame.index.to_numpy(), np.arange(decision - 95*300000, decision+1, 300000)):
            raise ValueError('Historical bars are not consecutive completed five-minute buckets')
        proposals = candidates(values, config['candidate_rules'], targets)
        windows[decision] = values
        proposed[decision] = proposals
        pools['random'].append(decision)
        for kind in proposals:
            pools[kind].append(decision)
    rng = np.random.default_rng(config['seed'])
    pools = {k: list(rng.permutation(v)) for k, v in pools.items()}
    selected, selection_sources = [], {}
    gap = config['minimum_window_gap_bars'] * 300000
    counts = dict.fromkeys(pools, 0)
    # Round-robin proposal strata; spacing covers the ENTIRE source window.
    while True:
        changed = False
        for kind, pool in pools.items():
            if counts[kind] >= config['requested_per_source']:
                continue
            while pool:
                decision = int(pool.pop())
                if all(abs(decision - previous) >= gap for previous in selected):
                    selected.append(decision)
                    selection_sources[decision] = kind
                    counts[kind] += 1
                    changed = True
                    break
        if not changed:
            break
    if not selected:
        raise ValueError('No eligible calibration windows')
    rng.shuffle(selected)
    samples, private_rows = [], []
    for decision in selected:
        sample_id = sha256(f"{config['protocol_id']}:{source['symbol']}:{decision}".encode())[:24]
        samples.append({'sample_id': sample_id, 'symbol': source['symbol'], 'decision_time_ms': decision,
                        'input_start_ms': decision-96*300000,
                        'bars': np.round(windows[decision], 8).tolist()})
        private_rows.append({'sample_id': sample_id, 'decision_time_ms': decision,
                             'selection_source_not_gold': selection_sources[decision],
                             'proposals_not_gold': json.dumps(proposed[decision])})
    bundle = {'protocol_id': config['protocol_id'],
              'definition_version': config.get('definition_version', 'pattern_close_v1_calibration'), 'samples': samples,
              'status_rule': config['human_status_rule']}
    if config.get('schema_version') == SCHEMA_VERSION:
        bundle.update(schema_version=SCHEMA_VERSION, label_definitions={k: PATTERNS[k] for k in targets},
                      labels=labels, bar_columns=['open', 'high', 'low', 'close', 'volume'],
                      bar_interval_ms=300000, context_bars=96, geometry_basis=config['geometry_basis'],
                      source_partition='train')
    bundle_hash = bundle_digest(bundle)
    bundle['bundle_sha256'] = bundle_hash
    output = root / 'reports' / config['protocol_id'] / bundle_hash[:12]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'samples.json', bundle)
    write_json(output / 'config.json', config)
    write_json(output / 'data_manifest.json', manifest)
    pd.DataFrame(private_rows).to_csv(output / 'candidate_audit_NOT_GOLD.csv', index=False)
    payload = json.dumps(bundle, ensure_ascii=False).replace('</', '<\\/')
    template = (Path(__file__).with_name('pattern_review.html')).read_text()
    (output / 'index.html').write_text(template.replace('__PATTERN_DATA__', payload))
    if config.get('schema_version') == SCHEMA_VERSION:
        (output / 'annotation_schema.json').write_bytes((root / 'schemas/pattern_annotations_v2.schema.json').read_bytes())
    write_json(output / 'preparation.json', {'status': 'prepared_for_human_review', 'human_annotations_in_prepared_bundle': 0,
               'requested_per_selection_source': config['requested_per_source'], 'actual_selection_counts_not_labels': counts,
               'sample_count': len(samples), 'calibration_only': True,
               'minute_rows': audit['minute_rows'], 'missing_minutes': audit['missing_minutes'],
               'config_sha256': sha256(json.dumps(config, sort_keys=True).encode()),
               'generator_sha256': sha256(Path(__file__).read_bytes()),
               'template_sha256': sha256(Path(__file__).with_name('pattern_review.html').read_bytes()),
               'source_events_sha256': sha256((root / config['source_events']).read_bytes()),
               'no_future_price_fields_in_bundle': True, 'minimum_window_gap_minutes': gap // 60000})
    print(json.dumps({'review_page': str(output / 'index.html'), 'sample_count': len(samples),
                      'selection_counts_not_labels': counts, 'human_annotations': 0}, ensure_ascii=False, indent=2))
    return output


def validate_answers(bundle, answers):
    if not isinstance(bundle, dict) or not isinstance(answers, dict):
        raise ValueError('Bundle and annotation export must be JSON objects')
    if bundle_digest(bundle) != bundle['bundle_sha256']:
        raise ValueError('Sample bundle content was modified')
    if answers.get('bundle_sha256') != bundle['bundle_sha256'] or answers.get('protocol_id') != bundle['protocol_id']:
        raise ValueError('Annotation export belongs to another sample bundle')
    if answers.get('definition_version') != bundle['definition_version']:
        raise ValueError('Annotation definition version differs')
    v2 = bundle.get('schema_version') == SCHEMA_VERSION
    if answers.get('schema_version') != bundle.get('schema_version'):
        raise ValueError('Annotation schema version differs; v1 labels need review in v2')
    if not isinstance(answers.get('annotations'), list):
        raise ValueError('annotations must be a list')
    if v2 and set(answers) != {'schema_version', 'protocol_id', 'bundle_sha256', 'definition_version', 'annotations'}:
        raise ValueError('Unexpected or missing export fields')
    samples = {s['sample_id']: s for s in bundle['samples']}
    records, seen = [], set()
    for item in answers.get('annotations', []):
        if not isinstance(item, dict):
            raise ValueError('Each annotation must be an object')
        if v2:
            required = {'sample_id', 'pattern_label', 'anchor_indices', 'formation_status', 'breakout_direction',
                        'confidence', 'annotator_id', 'annotated_at_utc'}
            if not required <= set(item) or set(item) - required - {'notes'}:
                raise ValueError('Unexpected or missing annotation fields')
        sample_id = item.get('sample_id')
        if sample_id not in samples or sample_id in seen:
            raise ValueError('Unknown or duplicate annotation identity')
        seen.add(sample_id)
        label = item.get('pattern_label')
        if label not in bundle.get('labels', LEGACY_LABELS):
            raise ValueError('Unknown pattern label')
        points = item.get('anchor_indices')
        count = len(PATTERNS[label]['anchor_roles']) if label in PATTERNS else 0
        confirm = bundle['status_rule'].get('pivot_confirm_bars', 2)
        if not isinstance(points, list) or len(points) != count or any(type(p) is not int or not confirm <= p < 96-confirm for p in points):
            raise ValueError('Target patterns require 5/3 anchors with confirmation bars on both sides; other/uncertain require none')
        if points != sorted(set(points)):
            raise ValueError('Anchor points must be unique and chronological')
        if v2 and count:
            values = PATTERNS[label]['polarity'] * np.asarray(samples[sample_id]['bars'])[points, 3]
            if any((values[i] - values[i+1]) * (-1)**i <= 0 for i in range(count-1)):
                raise ValueError('Anchor prices do not alternate as the selected pattern requires')
            if count == 5 and values[2] <= max(values[0], values[4]):
                raise ValueError('Head must be more extreme than both shoulders')
        state = item.get('formation_status')
        if count and state not in ('forming', 'breakout_observed', 'uncertain'):
            raise ValueError('Target pattern requires a formation status')
        if not count and state != 'not_applicable':
            raise ValueError('Other/uncertain has no target formation status')
        if v2:
            expected = ('down' if PATTERNS[label]['polarity'] == 1 else 'up') if state == 'breakout_observed' else {
                'forming': 'none', 'uncertain': 'uncertain', 'not_applicable': 'not_applicable'}[state]
            if item.get('breakout_direction') != expected:
                raise ValueError('Breakout direction conflicts with pattern/status')
            if not isinstance(item.get('notes', ''), str):
                raise ValueError('Notes must be text')
        if (item.get('confidence') not in ('high', 'medium', 'low')
                or not isinstance(item.get('annotator_id'), str) or not item['annotator_id'].strip()):
            raise ValueError('Human confidence and annotator identifier are required')
        try:
            timestamp = datetime.fromisoformat(item['annotated_at_utc'].replace('Z', '+00:00'))
            if timestamp.utcoffset() != timezone.utc.utcoffset(timestamp):
                raise ValueError('UTC required')
        except (KeyError, TypeError, AttributeError, ValueError):
            raise ValueError('Valid UTC annotation timestamp is required') from None
        records.append({**item, 'decision_time_ms': samples[sample_id]['decision_time_ms'],
                        'symbol': samples[sample_id].get('symbol'), 'protocol_id': bundle['protocol_id'],
                        'bundle_sha256': bundle['bundle_sha256'], 'schema_version': bundle.get('schema_version', 'legacy_v1'),
                        'definition_version': bundle['definition_version'], 'source': 'human_review',
                        'anchor_indices': json.dumps(points)})
    if not records:
        raise ValueError('There are no saved human annotations')
    return records


def anchor_records(bundle, records):
    """Resolve reviewed indices into named, timed, close-price anchors for training."""
    samples = {s['sample_id']: s for s in bundle['samples']}
    rows = []
    for record in records:
        sample = samples[record['sample_id']]
        points = json.loads(record['anchor_indices'])
        roles = PATTERNS[record['pattern_label']]['anchor_roles'] if points else []
        for order, (point, role) in enumerate(zip(points, roles)):
            rows.append({'sample_id': record['sample_id'], 'pattern_label': record['pattern_label'],
                         'annotator_id': record['annotator_id'], 'anchor_order': order, 'anchor_role': role,
                         'bar_index': point, 'bar_start_ms': sample['input_start_ms'] + point*300000,
                         'bar_end_ms': sample['input_start_ms'] + (point+1)*300000,
                         'close_price': sample['bars'][point][3]})
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/pattern_annotation_btc_v2.json')
    parser.add_argument('--import-annotations', type=Path)
    parser.add_argument('--bundle', type=Path, help='samples.json accompanying the reviewed page')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.import_annotations:
        if not args.bundle:
            parser.error('--import-annotations requires --bundle')
        bundle = json.loads(args.bundle.read_text())
        records = validate_answers(bundle, json.loads(args.import_annotations.read_text()))
        anchors = anchor_records(bundle, records)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
        destination = args.bundle.parent / f'human_annotations_{stamp}.csv'
        pd.DataFrame(records).to_csv(destination, index=False)
        anchor_destination = args.bundle.parent / f'human_anchors_{stamp}.csv'
        pd.DataFrame(anchors, columns=['sample_id', 'pattern_label', 'annotator_id', 'anchor_order', 'anchor_role',
            'bar_index', 'bar_start_ms', 'bar_end_ms', 'close_price']).to_csv(anchor_destination, index=False)
        print(f'Validated {len(records)} human annotations: {destination}')
        print(f'Resolved {len(anchors)} human-selected anchors: {anchor_destination}')
    else:
        prepare(json.loads((root / args.config).read_text()), root)
