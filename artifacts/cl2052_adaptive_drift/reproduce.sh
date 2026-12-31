#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
root=artifacts/cl2052_adaptive_drift
function drift52_run() { taskset -c 3 .venv/bin/python -m "$@"; }
if [[ ${1:-} == "--check" ]]; then
    sha256sum --check "$root/files.sha256"
    sha256sum --check "$root/practice.sha256"
else
    drift52_run scripts.continual.adaptive_drift52_bank develop screen
    drift52_run scripts.continual.adaptive_drift52_fit check fit screen
    drift52_run scripts.continual.adaptive_drift52_transfer same early late
    drift52_run scripts.continual.adaptive_drift52_report same early late
    if [[ $(drift52_run scripts.continual.adaptive_drift52_report check) == True ]]; then
        drift52_run scripts.continual.adaptive_drift52_transfer fresh
        drift52_run scripts.continual.adaptive_drift52_report fresh
    fi
    drift52_run scripts.continual.adaptive_drift52_report summary
fi
drift52_run pytest -q -p no:cacheprovider tests/test_adaptive_drift52.py
