#!/usr/bin/env bash
# Run in a separate checkout with the generated CL1978 NPZ and JSON outputs absent.
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
core=${CPU:-3}
python_module() {
  taskset -c "$core" .venv/bin/python -m "$@"
}
python_module scripts.continual.desk_physics
python_module scripts.continual.desk_physics_train elastic_normal elastic_blind base_normal base_blind
python_module scripts.continual.desk_physics_screen screen.json.gz base elastic
python_module scripts.continual.desk_physics_train mixed_normal mixed_blind
python_module scripts.continual.desk_physics_screen mixed.json.gz mixed
python_module scripts.continual.desk_physics_challenge proxy_constant proxy_both proxy_speed proxy_disk mjpg_both
python_module scripts.continual.desk_physics_report
python_module pytest -q -p no:cacheprovider tests/test_desk_physics.py
