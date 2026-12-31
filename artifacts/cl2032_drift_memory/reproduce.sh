#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
root=artifacts/cl2032_drift_memory
function lateral32_python() { taskset -c 3 .venv/bin/python -m "$@"; }
if [[ ${1:-} == "--check" ]]; then
    sha256sum --check "$root/files.sha256"
    sha256sum --check "$root/inputs.sha256"
else
    lateral32_python scripts.continual.lateral_memory32_trial level error
    lateral32_python scripts.continual.lateral_memory32_panel lock level error
    lateral32_python scripts.continual.lateral_memory32_report pilot-level pilot-error level error
    lateral32_python scripts.continual.lateral_memory32_signal
    lateral32_python scripts.continual.lateral_memory32_report summary
fi
lateral32_python pytest -q -p no:cacheprovider tests/test_lateral_memory32.py
