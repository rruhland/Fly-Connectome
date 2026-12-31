#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
function edge_python() { taskset -c 1 .venv/bin/python "$@"; }
function edge_run() {
    local module="$1"
    shift
    edge_python -m "scripts.continual.edge_return_$module" "$@"
}
function edge_tests() {
    edge_python -m pytest -q -p no:cacheprovider tests/test_edge_return.py
}
root=artifacts/cl1992_edge_return
if [[ ${1:-} == "--check" ]]; then
    sha256sum -c "$root/files.sha256"
    sha256sum -c "$root/inputs.sha256"
    edge_tests
    exit 0
fi
edge_run bank guard
edge_run records guard pilot practice
edge_run practice
edge_run fit all
edge_run fit tilt
edge_run pilot
edge_run live
edge_run score lock
for panel in steady earlier pressure switch images; do
    edge_run score "$panel"
    edge_run report "$panel"
    edge_run crossings "$panel"
done
edge_run roll
edge_run chart
edge_run summary
edge_tests
