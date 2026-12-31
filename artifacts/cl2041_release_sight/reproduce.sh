#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
root=artifacts/cl2041_release_sight
function sight41_python() { taskset -c 3 .venv/bin/python -m "$@"; }
if [[ ${1:-} == "--check" ]]; then
    sha256sum --check "$root/files.sha256"
    sha256sum --check "$root/inputs.sha256"
else
    sight41_python scripts.continual.release_sight41_scene develop
    sight41_python scripts.continual.release_sight41_fit
    sight41_python scripts.continual.release_sight41_scene original shift
    sight41_python scripts.continual.release_sight41_report develop original shift summary
    sight41_python scripts.continual.release_sight41_color
fi
sight41_python pytest -q -p no:cacheprovider tests/test_release_sight41.py
