#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
root=artifacts/cl2046_sight_play
function sight46_python() { taskset -c 3 .venv/bin/python -m "$@"; }
if [[ ${1:-} == "--check" ]]; then
    sha256sum --check "$root/files.sha256"
    sha256sum --check "$root/inputs.sha256"
else
    sight46_python scripts.continual.sight_play46
    sight46_python scripts.continual.sight_play46_report
    sight46_python scripts.continual.sight_play46_diagnose
fi
sight46_python pytest -q -p no:cacheprovider tests/test_sight_play46.py
