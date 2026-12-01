#!/usr/bin/env bash
set -euo pipefail

cpf_project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$cpf_project_root"
ssh -T -o BatchMode=yes cpf-huawei 'mkdir -p /home/ma-user/work/cryptopatternfusion'
rsync -az --itemize-changes --exclude '__pycache__/' --exclude '*.egg-info/' --exclude '.DS_Store' \
    --exclude '候选优化方法与论文_2026-11-03.md' \
    src configs tests scripts docs README.md pyproject.toml requirements.lock.txt \
    cpf-huawei:/home/ma-user/work/cryptopatternfusion/
