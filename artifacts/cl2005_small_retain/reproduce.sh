#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
function retain_python() { taskset -c 1 .venv/bin/python "$@"; }
function retain_run() {
    local module="$1"
    shift
    retain_python -m "scripts.continual.small_retain_$module" "$@"
}
function retain_tests() {
    retain_python -m pytest -q -p no:cacheprovider tests/test_small_retain.py
}
root=artifacts/cl2005_small_retain
if [[ ${1:-} == "--check" ]]; then
    sha256sum -c "$root/files.sha256"
    sha256sum -c "$root/inputs.sha256"
    retain_tests
    exit 0
fi
retain_run pilot
retain_run panel lock
for panel in steady change lag; do
    retain_run panel "$panel"
done
retain_run report
retain_run weak
retain_tests
