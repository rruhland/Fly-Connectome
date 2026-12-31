#!/usr/bin/env bash
# In a separate checkout with the six CL1994 .json.gz archives and summary.json absent.
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1
function run_orientation_module() { taskset -c 3 .venv/bin/python -m "$@"; }
run_orientation_module scripts.continual.ready_orientation_practice
run_orientation_module scripts.continual.ready_orientation_pilot
for case in ambiguity static moving; do
    run_orientation_module scripts.continual.ready_orientation_challenge "$case"
done
run_orientation_module scripts.continual.ready_orientation_delivery
run_orientation_module scripts.continual.ready_orientation_report
run_orientation_module pytest -q -p no:cacheprovider tests/test_ready_orientation.py tests/test_field_cameras.py
