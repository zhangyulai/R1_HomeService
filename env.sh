export SERVICE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ "$(pwd -P)" != "$SERVICE_ROOT" || ! -f "$SERVICE_ROOT/run.py" ]]; then
  echo "Run inside the R1_HomeService checkout" >&2
  return 1
fi
for service_dir in .venv .tmp .cache .runtime outputs; do
  if [[ -L "$SERVICE_ROOT/$service_dir" ]]; then
    echo "Refusing symlink in workspace: $service_dir" >&2
    return 1
  fi
done
unset service_dir
export HOME="$SERVICE_ROOT/.runtime/home" TMPDIR="$SERVICE_ROOT/.tmp" TMP="$SERVICE_ROOT/.tmp" TEMP="$SERVICE_ROOT/.tmp"
export XDG_CACHE_HOME="$SERVICE_ROOT/.cache" XDG_CONFIG_HOME="$SERVICE_ROOT/.runtime/config" XDG_DATA_HOME="$SERVICE_ROOT/.runtime/data"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" UV_CACHE_DIR="$XDG_CACHE_HOME/uv" TORCH_HOME="$XDG_CACHE_HOME/torch" HF_HOME="$XDG_CACHE_HOME/huggingface" MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" WARP_CACHE_PATH="$XDG_CACHE_HOME/warp" WP_CACHE_DIR="$XDG_CACHE_HOME/warp" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" __GL_SHADER_DISK_CACHE_PATH="$XDG_CACHE_HOME/gl" MESA_SHADER_CACHE_DIR="$XDG_CACHE_HOME/mesa" WANDB_MODE=disabled
export PYTHONPYCACHEPREFIX="$XDG_CACHE_HOME/pycache" PYTHONNOUSERSITE=1 PYTHONPATH="$SERVICE_ROOT:$SERVICE_ROOT/.venv/mjlab" PATH="$SERVICE_ROOT/.venv/bin:$PATH" MUJOCO_GL=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_CONFIG_FILE=/dev/null PIP_REQUIRE_VIRTUALENV=1 GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
unset PYTHONHOME PIP_TARGET PIP_PREFIX PIP_ROOT PIP_USER PIP_FIND_LINKS PIP_EXTRA_INDEX_URL PIP_INDEX_URL
ulimit -c 0
