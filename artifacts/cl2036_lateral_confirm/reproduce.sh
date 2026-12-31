#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
root=artifacts/cl2036_lateral_confirm
function confirm36_python() { taskset -c 3 .venv/bin/python -m "$@"; }
if [[ ${1:-} == "--check" ]]; then
    sha256sum --check "$root/files.sha256"
    sed 's#  /workspace/Fly-Connectome/#  #' "$root/inputs.sha256" | sha256sum --check -
else
    confirm36_python scripts.continual.lateral_confirm36 lock absent image biased
    confirm36_python scripts.continual.lateral_confirm36_report absent image biased summary
    confirm36_python scripts.continual.lateral_confirm36_diagnose
fi
confirm36_python pytest -q -p no:cacheprovider tests/test_lateral_confirm36.py
