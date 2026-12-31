#!/usr/bin/env bash
# Separate checkout with CL1998 measurement archives and summary.json absent.
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
function run_descent_module() { taskset -c 3 .venv/bin/python -m "$@"; }
for case in pilot desk lateral depth negative; do
    run_descent_module scripts.continual.descent_reference_panel "$case"
done
run_descent_module scripts.continual.descent_reference_score
run_descent_module pytest -q -p no:cacheprovider tests/test_descent_reference.py tests/test_ready_orientation.py tests/test_resting_pitch.py
