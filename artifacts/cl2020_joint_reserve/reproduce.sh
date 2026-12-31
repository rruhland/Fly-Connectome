#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
root=artifacts/cl2020_joint_reserve
function reserve_python() { taskset -c 3 .venv/bin/python "$@"; }
function reserve_module() {
    local module="$1"
    shift
    reserve_python -m "scripts.continual.joint_reserve_$module" "$@"
}
function reserve_tests() {
    reserve_python -m pytest -q -p no:cacheprovider tests/test_joint_reserve.py
}
if [[ ${1:-} == "--check" ]]; then
    sha256sum --check "$root/files.sha256"
    sha256sum --check "$root/inputs.sha256"
    reserve_tests
    exit 0
fi
for step in fit trial pilot credit learn session analysis; do reserve_module "$step"; done
reserve_module panel lock weak ordinary change
reserve_module report
reserve_module rounding
reserve_module gap
reserve_tests
