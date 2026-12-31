#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
root=artifacts/cl2056_steer_flight
function steer56_run() { taskset -c 3 .venv/bin/python -m "$@"; }
if [[ ${1:-} == "--check" ]]; then
    sha256sum --check "$root/files.sha256"
    sha256sum --check "$root/practice.sha256"
else
    steer56_run scripts.continual.steer_flight56_bank pilot practice screen
    steer56_run scripts.continual.steer_flight56_practice
    steer56_run scripts.continual.steer_flight56_fit learned current screen
    for k in same early late fresh; do
        steer56_run scripts.continual.steer_flight56_transfer "$k"
        steer56_run scripts.continual.steer_flight56_report "$k"
    done
    steer56_run scripts.continual.steer_flight56_report summary
    steer56_run scripts.continual.steer_flight56_contacts
    steer56_run scripts.continual.steer_flight56_stop
fi
steer56_run pytest -q -p no:cacheprovider tests/test_steer_flight56.py
