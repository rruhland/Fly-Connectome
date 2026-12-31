#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
root=artifacts/cl1959_soft_contact
function contact_python() { taskset -c 1 .venv/bin/python "$@"; }
function contact_train() { contact_python -m scripts.continual.soft_contact_train "$@"; }
contact_train 195901 --epochs 100 --sigma 1.5
contact_python - <<'PY'
from scripts.continual import soft_contact_train as t
import numpy as np
for seed,w in [(195902,t.train.start()),(195903,np.load(t.PARENT)['weights']*.24)]:
    with (t.ROOT/f'start-{seed}.npz').open('xb') as out:
        np.savez_compressed(out,weights=w)
PY
for seed in 195902 195903; do
   contact_train "$seed" --epochs 150 --count 32 --size 32 --sigma 1.05 --steps 29 --start "$root/start-$seed.npz"
done
contact_python -m scripts.continual.soft_contact_capacity
contact_train 195905 --start artifacts/cl1956_field_rates/quick-195601.npz --epochs 230 --sigma 1.05 --size 32 --count 32 --steps 32 --curriculum
contact_train 195906 --epochs 160 --sigma 1.25 --size 28 --count 32 --steps 29 --residual
contact_train 195907 --start "$root/start-195902.npz" --epochs 180 --sigma 1.1 --size 28 --count 28 --steps 29 --launch
contact_train 195908 --epochs 160 --count 48 --size 28 --sigma 1.45 --steps 30 --reserve
contact_train 195909 --epochs 150 --count 48 --size 28 --sigma 1.35 --steps 31 --deferred
contact_python - <<'PY'
from scripts.continual import soft_contact_capacity as s
with (s.train.ROOT/'capacity-soft.npz').open("xb") as out:
    s.np.savez_compressed(out,**s.search(seed=195910, group='soft'))
PY
contact_train 195911 --epochs 140 --count 28 --size 28 --sigma 1.05 --steps 27 --group soft --start "$root/start-195902.npz"
contact_python -m scripts.continual.soft_contact_pilots --save
contact_python -m scripts.continual.soft_contact_choice_fit
contact_python -c 'from scripts.continual.soft_contact_score import fit_control; fit_control()'
contact_python -m scripts.continual.soft_contact_score
contact_python -m scripts.continual.soft_contact_camera
contact_python -m scripts.continual.soft_contact_stability
contact_python -m scripts.continual.soft_contact_height
contact_python -m pytest -q tests/test_soft_contact.py
