#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
function run_roll_play_module() { taskset -c 3 .venv/bin/python -m "$@"; }
root=artifacts/cl2012_roll_play
sha256sum -c artifacts/cl2001_roll_return/held.sha256
if [[ ${1:-} == "--check" ]]; then
    sha256sum -c "$root/files.sha256"
    sha256sum -c "$root/held.sha256"
else
    if [[ -e "$root/summary.json" || -e "$root/results.csv" ]]; then
        echo 'Found a completed score. Use --check here or regenerate in a separate checkout.' >&2
        exit 1
    fi
    grep -v '  artifacts/cl2012_roll_play/pilot.json.gz$' "$root/held.sha256" | sha256sum -c -
    run_roll_play_module scripts.continual.roll_play_panel pilot
    run_roll_play_module scripts.continual.roll_play_panel study
    run_roll_play_module scripts.continual.roll_play_score
fi
run_roll_play_module pytest -q -p no:cacheprovider tests/test_roll_play.py
