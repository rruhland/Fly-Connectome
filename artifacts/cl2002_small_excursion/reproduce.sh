#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
function excursion_python() { taskset -c 1 .venv/bin/python "$@"; }
function excursion_run() {
    local module="$1"
    shift
    excursion_python -m "scripts.continual.small_excursion_$module" "$@"
}
function excursion_tests() {
    excursion_python -m pytest -q -p no:cacheprovider tests/test_small_excursion.py
}
root=artifacts/cl2002_small_excursion
if [[ ${1:-} == "--check" ]]; then
    sha256sum -c "$root/files.sha256"
    sha256sum -c "$root/inputs.sha256"
    excursion_tests
    exit 0
fi
excursion_run screen
excursion_run practice
excursion_run fit constant prediction during
excursion_run panel pilot
excursion_run panel lock
for panel in first bias coarse payload images; do
    excursion_run panel "$panel"
done
excursion_run report
excursion_tests
