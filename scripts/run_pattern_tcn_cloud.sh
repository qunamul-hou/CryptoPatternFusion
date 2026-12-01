#!/usr/bin/env bash
set -euo pipefail

cpf_project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$cpf_project_root"
export PYTHONPATH="$cpf_project_root/src${PYTHONPATH:+:$PYTHONPATH}"
cpf_python=/home/ma-user/work/cpf-env/bin/python

"$cpf_python" - <<'PY'
import hashlib
import json
from pathlib import Path

manifest=json.loads(Path('pattern_tcn_package_manifest.json').read_text())
for name,expected in manifest['files'].items():
    if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=expected:
        raise SystemExit(f'Package file checksum mismatch: {name}')
print(f'Package verified: {len(manifest["files"])} files; {manifest["known_labels"]} known labels',flush=True)
PY

"$cpf_python" -m unittest discover -s tests -p test_pattern_deep.py -v
"$cpf_python" -u -m cpf pattern-deep-run --config configs/pattern_tcn_smoke_v1.json 2>&1 | tee pattern_tcn_train.log
