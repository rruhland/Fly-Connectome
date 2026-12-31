#!/usr/bin/env bash
# Run from a separate checkout with this study's generated JSON and GZIP outputs absent.
set -euo pipefail
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
support_arc_module() {
  taskset -c 3 .venv/bin/python -m "$@"
}
sha256sum -c artifacts/cl1982_support_arc/{lock,radius,history,entry,loss,tilt,retreat}.sha256
support_arc_module scripts.continual.support_arc_pilot
support_arc_module scripts.continual.support_arc_scene
for i in 0 3 6 9
do
  support_arc_module scripts.continual.support_arc_challenge passive "$i" "$((i+3))"
  support_arc_module scripts.continual.support_arc_challenge responsive "$i" "$((i+3))"
  support_arc_module scripts.continual.support_arc_radius "$i" "$((i+3))"
done
support_arc_module scripts.continual.support_arc_buffer_check
support_arc_module scripts.continual.support_arc_history
support_arc_module scripts.continual.support_arc_entry
support_arc_module scripts.continual.support_arc_retention
support_arc_module scripts.continual.support_arc_tilt
support_arc_module scripts.continual.support_arc_retreat_score
support_arc_module scripts.continual.support_arc_report
support_arc_module pytest -q -p no:cacheprovider tests/test_support_arc.py tests/test_release_optics.py
