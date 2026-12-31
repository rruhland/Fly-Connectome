#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
root=artifacts/cl2009_roll_desk
if [[ ${1:-} == "--check" ]]; then
    sha256sum -c "$root/files.sha256"
    sha256sum -c "$root/held.sha256"
else
    grep -v '  artifacts/cl2009_roll_desk/pilot.json.gz$' "$root/held.sha256" | sha256sum -c -
    for name in pilot study; do
        taskset -c 3 .venv/bin/python -m scripts.continual.roll_desk_score "$name"
    done
fi
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_roll_desk.py
