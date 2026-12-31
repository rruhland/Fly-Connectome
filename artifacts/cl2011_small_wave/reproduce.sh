#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
function wave_python() { taskset -c 1 .venv/bin/python "$@"; }
function wave_run() {
    local module="$1"
    shift
    wave_python -m "scripts.continual.small_wave_$module" "$@"
}
function wave_tests() {
    wave_python -m pytest -q -p no:cacheprovider tests/test_small_wave.py
}
root=artifacts/cl2011_small_wave
if [[ ${1:-} == "--check" ]]; then
    sha256sum -c "$root/files.sha256"
    sha256sum -c "$root/inputs.sha256"
    wave_tests
    exit 0
fi
wave_run diagnose
wave_run practice
wave_run trial
wave_run panel lock weak ordinary change
wave_run report
wave_tests
