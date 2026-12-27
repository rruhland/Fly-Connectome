# CL1833 · The recorded width errors cluster

On seven affected Desk 65 attempts, five had consecutive unusually large marks within 150 ms of activation. The [single-frame estimate](../cl1832_return_speed/README.md) would have a chance on only 55 and 58 under an optimistic reconstruction. The public data provide offsets from a moving face and wrist presence. They do not give both absolute image tracks or independent wrist timestamps. The real flight channel retained positions. This is a test of a size-sensitive estimator.

Try predicting size failure from the current and last relative side positions and elapsed time. Learn from the three nearest early observations in the opposing half of the eight previously inspected drops. This measures the possibility of making a more representative simulated sensor. The learner never sees these labels.

| Desk 65 split | Large matched | Other marks flagged | Pairs covered |
|---|---:|---:|---:|
| First four predicting last four | 4 / 4 | 4 | 1 / 1 |
| Reverse | 6 / 8 | 1 | 2 / 4 |
| Combined | 10 / 12 | 5 | 3 / 5 |
| Fixed rate threshold | 12 / 12 | 9 | 5 / 5 |
| Overall majority | 0 / 12 | 0 | 0 / 5 |

The nearest-neighbor estimate failed the limit of four additional marks. One extra flag also appeared from 150 to 300 ms on the first half. With all eight as donors the estimate on CL1813 produced 41 flags and 16 adjacent pairs, versus 11 actual flags and no pairs. On CL1824 it produced nine flags and three pairs, versus seven actual flags and no pairs. Treat these as simulated stresses. Isolate the effect of losing a second measurement in [CL1834](../cl1834_size_blackout/README.md) before fitting any more camera parameters. Main run 1.52 CPU seconds.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/descent_recheck.py) · [Tests](../../tests/test_descent_recheck.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.descent_recheck
.venv/bin/python -m pytest -q tests/test_descent_recheck.py
```
