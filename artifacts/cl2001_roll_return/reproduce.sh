#!/usr/bin/env bash
# Run from the repository root. Use --check for a completed archive.
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
function run_visit_module() { taskset -c 3 .venv/bin/python -m "$@"; }
root=artifacts/cl2001_roll_return
if [[ ${1:-} == "--check" ]]; then
    sha256sum -c "$root/files.sha256"
    sha256sum -c "$root/held.sha256"
else
    # Reproduction uses a separate checkout with measurement and score outputs absent.
    for path in "$root"/{pilot.json.gz,held.json.gz,summary.json,results.csv}; do
        if [[ -e "$path" ]]; then
            echo "Found $path. Run with --check to verify saved outputs." >&2
            exit 1
        fi
    done
    grep -v '  artifacts/cl2001_roll_return/pilot.json.gz$' "$root/held.sha256" | sha256sum -c -
    run_visit_module scripts.continual.roll_return_panel pilot
    run_visit_module scripts.continual.roll_return_panel held
    run_visit_module scripts.continual.roll_return_score
fi
run_visit_module pytest -q -p no:cacheprovider tests/test_roll_return.py tests/test_descent_reference.py tests/test_ready_orientation.py
