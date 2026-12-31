#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
root=artifacts/cl2027_cycle_margin
function margin_python() { taskset -c 3 .venv/bin/python -m "$@"; }
if [[ ${1:-} == "--check" ]]; then
    sha256sum --check "$root/files.sha256"
else
    for step in screen replay flight phase slope disk trim report; do
        margin_python "scripts.continual.cycle_margin_$step"
    done
fi
margin_python pytest -q -p no:cacheprovider tests/test_cycle_margin.py
