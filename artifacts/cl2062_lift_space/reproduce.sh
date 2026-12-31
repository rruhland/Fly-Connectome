#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
root=artifacts/cl2062_lift_space
function lift62_run() { taskset -c 3 .venv/bin/python -m "$@"; }
if [[ ${1:-} == "--check" ]]; then
    sha256sum --check "$root/files.sha256"
    sha256sum --check "$root/practice.sha256"
else
    lift62_run scripts.continual.lift_space62_bank pilot practice screen
    lift62_run scripts.continual.lift_space62_practice
    lift62_run scripts.continual.lift_space62_fit learned current screen
    for k in same fresh early late; do
        lift62_run scripts.continual.lift_space62_transfer "$k"
        lift62_run scripts.continual.lift_space62_report "$k"
    done
    lift62_run scripts.continual.lift_space62_report summary
    lift62_run scripts.continual.lift_space62_timing
fi
lift62_run pytest -q -p no:cacheprovider tests/test_lift_space62.py
