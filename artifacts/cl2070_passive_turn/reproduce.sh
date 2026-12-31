#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
root=artifacts/cl2070_passive_turn
function passive_turn_python() { taskset -c 4 .venv/bin/python -B -m "$@"; }
if [[ ${1:-} == "--check" ]]; then
    sha256sum --check "$root/files.sha256"
    sha256sum --check "$root/inputs.sha256"
else
    passive_turn_python scripts.continual.passive_turn70_live
    passive_turn_python scripts.continual.passive_turn70_scene
    passive_turn_python scripts.continual.passive_turn70_pair
    passive_turn_python scripts.continual.passive_turn70_opportunity
    passive_turn_python scripts.continual.passive_turn70_score
fi
passive_turn_python pytest -q -p no:cacheprovider tests/test_passive_turn70.py
