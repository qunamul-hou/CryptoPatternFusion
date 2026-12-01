"""Prepare a small, hash-listed cloud bundle; never connects to or starts cloud resources."""
import io
import argparse
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path

from cpf.data import sha256
from cpf.patterns import load_dataset, read_sample_csv


def package(root, settings_path='configs/pattern_tcn_smoke_v1.json'):
    settings=json.loads((root/settings_path).read_text())
    architecture=settings.get('architecture','tcn')
    ssl=settings.get('experiment')=='masked_representation'
    bundle_name='pattern_ssl' if ssl else f'pattern_{architecture}'
    if architecture not in ('tcn','patchtst'):
        raise ValueError('Use tcn or patchtst package settings')
    config=json.loads((root/settings['pattern_config']).read_text())
    _,_,known,_,_=load_dataset(config,root)
    baseline=Path(settings['cpu_baseline_run'])
    paths=[p.relative_to(root) for p in sorted((root/'src/cpf').glob('*.py'))]
    paths += [Path(p) for p in ('pyproject.toml','requirements.lock.txt',settings_path,
        settings['pattern_config'],'scripts/prepare_pattern_review.py',f'scripts/run_{bundle_name}_cloud.sh','tests/test_patterns.py',
        'tests/test_pattern_deep.py',config['bundle_path'],config['annotations_path'])]
    paths += [Path('docs/形态TCN云端第一步_2026-11-12.md')]
    if architecture=='patchtst':
        tcn=Path(settings['tcn_baseline_run'])
        if json.loads((root/tcn/'status.json').read_text())['status']!='completed':
            raise ValueError('Completed frozen TCN results are required')
        if json.loads((root/tcn/'config.json').read_text())!=config:
            raise ValueError('Frozen TCN data configuration differs')
        if not read_sample_csv(root/tcn/'dataset.csv').equals(known.reset_index(drop=True)):
            raise ValueError('Frozen TCN split differs')
        paths += [Path('tests/test_pattern_patchtst.py'),Path('docs/形态PatchTST对照_2026-11-20.md')]
        paths += [tcn/name for name in ('status.json','config.json','settings.json','dataset.csv','fit_manifest.json',
            'metrics.json','source_hashes.json','environment.json','history.json',
            'validation_tcn_predictions.csv','smoke_eval_tcn_predictions.csv')]
    unlabeled_count=None
    if ssl:
        from cpf.pattern_ssl_data import load_unlabeled
        _,unlabeled,_=load_unlabeled(settings,root,known)
        unlabeled_count=len(unlabeled)
        folder=Path(settings['unlabeled_data_dir'])
        paths += [folder/name for name in ('manifest.json','windows.csv','windows.npz')]
        paths += [Path('tests/test_pattern_ssl.py'),Path('docs/形态自监督对照_2026-11-20.md')]
        patch=Path(settings['patchtst_baseline_run'])
        if json.loads((root/patch/'status.json').read_text())['status']!='completed' or json.loads((root/patch/'config.json').read_text())!=config:
            raise ValueError('Completed matching PatchTST baseline required')
        paths += [patch/name for name in ('status.json','config.json','settings.json','dataset.csv','fit_manifest.json',
            'metrics.json','comparison.csv','source_hashes.json','environment.json',
            'validation_patchtst_predictions.csv','smoke_eval_patchtst_predictions.csv')]
    paths += [baseline/name for name in ('config.json','status.json','dataset.csv','features.npz')]
    paths += [baseline/f'{part}_{model}_predictions.csv' for part in ('validation','smoke_eval') for model in ('prior','seq_lr','pca_lr')]
    contents=[]
    for path in paths:
        absolute=root/path
        if path.is_absolute() or '..' in path.parts or absolute.is_symlink() or not absolute.resolve().is_relative_to(root.resolve()):
            raise ValueError('Only regular project files may enter this bundle')
        raw=absolute.read_bytes();contents.append((str(path),raw))
    manifest={'purpose':f'{bundle_name}_smoke_preparation_only','architecture':architecture,
        'known_labels':len(known),'partition_counts':known.partition.value_counts().to_dict(),
        'unlabeled_windows':unlabeled_count,'experiment':settings.get('experiment','supervised'),
        'settings_path':settings_path,'files':{name:sha256(raw) for name,raw in contents},'gpu_started':False}
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
    output=root/'reports'/f'{bundle_name}_cloud_{stamp}.tar.gz';output.parent.mkdir(exist_ok=True)
    with tarfile.open(output,'w:gz') as archive:
        for name,raw in contents+[(f'{bundle_name}_package_manifest.json',(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode())]:
            info=tarfile.TarInfo(name);info.size=len(raw);info.mode=0o644;archive.addfile(info,io.BytesIO(raw))
    with tarfile.open(output,'r:gz') as archive:
        for name,digest in manifest['files'].items():
            if sha256(archive.extractfile(name).read())!=digest:
                raise ValueError('Archive hash verification failed')
    print(json.dumps({'package':str(output),'sha256':sha256(output.read_bytes()),'files':len(contents),
        'known_labels':len(known),'cloud_connected':False,'neural_training_executed':False},ensure_ascii=False,indent=2))
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/pattern_tcn_smoke_v1.json')
    args=parser.parse_args()
    package(Path(__file__).resolve().parents[1],args.config)
