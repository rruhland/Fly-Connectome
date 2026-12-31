#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
function rebound_python() { taskset -c 1 .venv/bin/python "$@"; }
function rebound_run() {
    local task="$1"
    shift
    rebound_python -m "scripts.continual.rebound_error_$task" "$@"
}
root=artifacts/cl1968_rebound_error
if [[ ${1:-} == "--check" ]]; then
    sha256sum -c "$root/files.sha256"
    sha256sum -c "$root/inputs.sha256"
    rebound_python -m pytest -q -p no:cacheprovider tests/test_rebound_error.py
    exit 0
fi
rebound_run train 196801 --iters 130 --size 30 --count 32 --sigma 1.25
rebound_run train 196802 --iters 300 --size 32 --count 64 --steps 40 --sigma .95
for mode in carry fixed body; do
    rebound_run sequence 196805 --mode "$mode" --iters 180 --count 32 --size 30 --steps 38 --sigma 1.1
done
for mode in carry constant; do
    rebound_run active_fit 196807 --mode "$mode" --iters 180 --count 36 --size 30
done
rebound_run pilot "$root/carry-196801.npz" --save pilot1
rebound_run proxy "$root/carry-196801.npz" --modes reset carry body wrong --save proxy1
for j in 2 5; do
    source_npz="$root/carry-19680$j.npz"
    rebound_run pilot "$source_npz" --modes carry frozen no_ball no_body wrong first last --save "pilot$j"
    rebound_run proxy "$source_npz" --modes reset carry body wrong last --save "proxy$j"
done
rebound_run score pilot --modes carry joint reverse without_height without_phase quick fixed context --save proxy7
if [[ ! -e "$root/inputs.sha256" ]]; then
    rebound_python - <<'PIN'
from scripts.continual import rebound_error_score as s
with (s.ROOT/'inputs.sha256').open('x') as stream:
    for path,digest in s.pins().items():
        print(f'{digest}  {path}',file=stream)
PIN
fi
rebound_run score steady
rebound_run score change --modes carry body optics zero first last wrong shuffled reset quick desk fixed body_fit context flip_height flip_lag
rebound_run score prior --modes carry reset quick desk fixed body wrong context
rebound_run score images --modes carry reset fixed body wrong
rebound_run report
rebound_python -m scripts.continual.rebound_motion
rebound_python -m scripts.continual.rebound_summary
rebound_python -m pytest -q -p no:cacheprovider tests/test_rebound_error.py
