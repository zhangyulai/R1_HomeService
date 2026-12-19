#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
test -f run.py && test -f env.sh || exit 1
if [[ ! -x .venv/bin/python || ! -f .venv/lib/python3.10/site-packages/mujoco/__init__.py ]]; then
  bash scripts/setup.sh --runtime
fi
source ./env.sh
if (( $# == 0 )); then
  set -- --mode full_task --record
fi
exec .venv/bin/python -B -u run.py "$@"
