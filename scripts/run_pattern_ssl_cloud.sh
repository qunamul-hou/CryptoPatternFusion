#!/usr/bin/env bash
set -euo pipefail

cpf_project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$cpf_project_root"
export PYTHONPATH="$cpf_project_root/src${PYTHONPATH:+:$PYTHONPATH}"
cpf_python=/home/ma-user/work/cpf-env/bin/python

{
"$cpf_python" - <<'PY'
import hashlib
import json
from pathlib import Path
import torch

manifest=json.loads(Path('pattern_ssl_package_manifest.json').read_text())
for name,expected in manifest['files'].items():
    if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=expected:
        raise SystemExit(f'Package file checksum mismatch: {name}')
if not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable: start the existing GPU Notebook and retry')
print(f'Package verified: {len(manifest["files"])} files; {manifest["known_labels"]} known labels; {manifest["unlabeled_windows"]} unlabeled windows',flush=True)
print(f'PyTorch={torch.__version__}; GPU={torch.cuda.get_device_name()}',flush=True)
PY

"$cpf_python" -m unittest discover -s tests -p test_pattern_ssl.py -v
"$cpf_python" -u -m cpf pattern-ssl-run --config configs/pattern_ssl_smoke_v1.json
} 2>&1 | tee pattern_ssl_train.log

"$cpf_python" - <<'PY'
import hashlib
import json
import re
import tarfile
from pathlib import Path

root=Path.cwd()
log=root/'pattern_ssl_train.log'
matches=[Path(name).resolve() for name in re.findall(
    r'^Completed pattern SSL smoke: (.+)$',log.read_text(),re.MULTILINE)
    if Path(name).resolve().parent==root/'artifacts'
    and Path(name).name.startswith('cpf_pattern_patchtst_ssl_smoke_v1_')]
if len(matches)!=1:
    raise SystemExit('Expected one completed formal SSL run; results were not exported')
run=matches[0]
if json.loads((run/'status.json').read_text())['status']!='completed' or json.loads((run/'smoke_checks.json').read_text())['status']!='passed':
    raise SystemExit('Formal run has not passed all checks')
output=root/'cpf_pattern_ssl_results.tar.gz'
with tarfile.open(output,'w:gz') as archive:
    archive.add(run,arcname=run.name)
    archive.add(log,arcname=log.name)
print(f'Results ready: {output}')
print(f'SHA256: {hashlib.sha256(output.read_bytes()).hexdigest()}')
PY
