#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source ./env.sh
if [[ ! -x .venv/bin/python ]]; then
    echo 'Install the project .venv and MJLab requirements first.' >&2
    exit 1
fi
if [[ "${USE_PPO_CUDA:-0}" == 1 ]]; then
    test -d .runtime/ppo_cuda/torch || { echo 'See TRAINING.md for the optional CUDA overlay.' >&2; exit 1; }
    export PYTHONPATH="$SERVICE_ROOT/.runtime/ppo_cuda:$PYTHONPATH"
fi
exec .venv/bin/python -B -u -m training.train "$@"
