#!/usr/bin/env bash
# A runtime-only installation can be upgraded by running this script without flags.
set -euo pipefail
cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if (( $# > 1 )) || [[ $# == 1 && "$1" != --runtime ]]; then
  echo "Usage: bash scripts/setup.sh [--runtime]" >&2
  exit 2
fi
mode=${1:-full}
for f in run.py env.sh scripts/setup.sh scripts/bootstrap.py scripts/runtime_requirements.txt; do
  if [[ ! -f "$f" || -L "$f" ]]; then
    echo "Unexpected checkout layout at $f" >&2
    exit 1
  fi
done
if [[ -L scripts || ( -L .venv/lib64 && "$(readlink .venv/lib64)" != lib ) ]]; then
  echo "Unexpected link in the project path" >&2
  exit 1
fi
source ./env.sh
# Do not descend into unrelated scratch trees or follow links during installation.
for dir in .venv .runtime .cache outputs; do
  if [[ -d "$dir" && -n "$(find "$dir" -type l ! -path .venv/lib64 -print -quit)" ]]; then
    echo "Unexpected symlink in $dir" >&2
    exit 1
  fi
done
mkdir -p .runtime/{home,config,data} .tmp .cache outputs/{logs,videos,traces,screenshots}
exec 8>>outputs/logs/setup.lock
flock 8

venv_python=.venv/bin/python
if [[ ! -x "$venv_python" ]]; then
  py=${PYTHON310:-/usr/bin/python3.10}
  if ! "$py" -IB -c 'import sys; sys.exit(sys.version_info[:2] != (3, 10))'; then
    echo "Set PYTHON310 to the path to CPython 3.10" >&2
    exit 1
  fi
  "$py" -IB -m venv --copies --without-pip .venv
fi
"$venv_python" -IB - <<'PY'
from pathlib import Path
import sys

if (Path(sys.prefix).resolve() != Path.cwd() / ".venv" or sys.prefix == sys.base_prefix
        or sys.version_info[:2] != (3, 10)):
    raise SystemExit("Expected a project-local Python 3.10 virtual environment")
PY
if ! "$venv_python" -IB -m pip --version >/dev/null 2>&1; then
  "$venv_python" -IB scripts/bootstrap.py
fi

# The two fully pinned training locks are installed separately so that the
# MJLab managers cannot replace the native MuJoCo version used by the task.
install_lock() {
  local lock="$1" directory="$2" missing
  shift 2
  missing=$("$venv_python" -IB - "$lock" "$directory" <<'PY'
import importlib.metadata as md
from pathlib import Path
import re
import sys

def key(name):
    return re.sub(r"[-_.]+", "-", name).lower()

installed = {key(p.name): p.version for p in md.distributions(path=[sys.argv[2]])}
for raw in Path(sys.argv[1]).read_text().splitlines():
    line = raw.strip()
    if line and not line.startswith(("#", "--")):
        package, version = line.split("==")
        if installed.get(key(package)) != version:
            print(line)
PY
)
  if [[ -n "$missing" ]]; then
    "$venv_python" -IB -m pip install --only-binary=:all: --no-deps --timeout 60 "$@" -r "$lock"
  fi
}
site=.venv/lib/python3.10/site-packages
if [[ "$mode" == --runtime ]]; then
  install_lock scripts/runtime_requirements.txt "$site"
else
  install_lock requirements.txt "$site"
  install_lock scripts/mjlab_requirements.txt .venv/mjlab --target .venv/mjlab --upgrade
fi
"$venv_python" -IB -m pip check
"$venv_python" -IB -c 'import glfw, mujoco, numpy, OpenGL, PIL, scipy, yaml; print("MuJoCo ready", mujoco.__version__)'
if [[ "$mode" == full ]]; then
  "$venv_python" -B -c 'import torch, training.mjlab_bridge; print("Training ready", torch.__version__)'
fi
