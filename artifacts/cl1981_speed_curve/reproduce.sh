#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
function curve_python() { taskset -c 1 .venv/bin/python "$@"; }
function curve_run() {
    local module="$1"
    shift
    curve_python -m "scripts.continual.speed_curve_$module" "$@"
}
root=artifacts/cl1981_speed_curve
if [[ ${1:-} == "--check" ]]; then
    sha256sum -c "$root/files.sha256"
    sha256sum -c "$root/inputs.sha256"
    curve_python -m pytest -q -p no:cacheprovider tests/test_speed_curve.py
    exit 0
fi
curve_run calibration
curve_run bank practice
curve_run bank pilot
for kind in teachers curve constant flat; do curve_run practice "$kind"; done
curve_run pilot pilot103
curve_run experiment
if [[ ! -e "$root/inputs.sha256" ]]; then
    curve_python - <<'PIN'
from scripts.continual import speed_curve_score as s
with (s.ROOT/'inputs.sha256').open('x') as stream:
    for path,digest in sorted(s.inputs().items()):
        print(f'{digest}  {path}',file=stream)
PIN
fi
for panel in steady switch sparse earlier images; do curve_run score "$panel"; done
curve_run support
curve_run loss
curve_run disk
curve_run report
curve_run chart
curve_python -m pytest -q -p no:cacheprovider tests/test_speed_curve.py
