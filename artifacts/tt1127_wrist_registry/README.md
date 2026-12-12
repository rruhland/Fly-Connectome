# TT1126 enrollment audit

The sealed [TT1126 protocol](../tt1126_wrist_fresh/protocol.json) reports 2,480 exclusion files. The [supplied list](../tt1126_wrist_fresh/sources.json.gz) holds 2,396 of them. TT562 also adds 84 earlier stock games inside the allocator. The [audit](summary.json) records those additional hashes. It checked the supplied hashes and reran the allocator with all 2,480 files. Every assigned card, release, seed, continuation and fingerprint exactly matched the original deck. No assignments changed.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 1 .venv/bin/python -m scripts.experimental.tt1127_wrist_registry
```
