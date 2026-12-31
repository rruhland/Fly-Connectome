# Are the local saves compatible over complete games?

**Mixed. Retain [CL2017](../cl2017_rival_guarded/README.md) for the clean comparison.** A shorter inner swing and four-read update were combined with smoother support through recovery. Both groups had 20 of 24 scores past two and every legal return received a physical reply. The first group lost four returns relative to settle. The second gained 79 but failed the clearance requirement. Both rosters were used to explore movements. The public ball estimate and extra opponent RGB view from TT2260 remain essential.

| 24 complete games each | Earlier | Next |
|---|---:|---:|
| Settle / CL2017 / combined totals | 181 / 187 / 177 | 139 / 203 / 218 |
| Corresponding medians | 7 / 7.5 / 6.5 | 5 / 6.5 / 8.5 |
| Combined, counting only until first overlap | 177, median 6.5 | 214, median 7.5 |
| Combined immediate / at least ten / best | 0 / 6 / 25 | 1 / 10 / 26 |
| Four-read update / inner movement uses | 38 / 7 | 46 / 10 |
| Opponent replies / fallbacks / multiple changes | 177 / 4 / 146 | 218 / 2 / 179 |
| Measured speed RMS, jerk per speed, fast turns/s | 1.427, 962, 5.02 | 1.460, 959, 4.99 |
| Policy p99 in ms / late decisions | 62.9 / 372 | 60.2 / 461 |

The stock independent witness confirmed all serves, returns and subsequent failures. Opponent misses preserve the score, serves add nothing. The first difference against CL2017 saved two nominal shots on next and none on earlier, with no directly displaced award. Subsequent returns diverged. After removing the largest single improvement, differences vs CL2017 became −23 and −6. This is a combination of acquired motor changes with the ordinary player's ongoing optical memory. It cannot establish a new learning benefit.

The CAD shadow detected two racket/table overlaps on next in games 10 and 16 (zero-based), at 0.84 and 2.68 mm. Both had seven credits at first overlap. No overlap in the earlier games. Late decisions and the clearance failures both matter for deployment. Costs about 1,420 CPU seconds for scored play, independent replay and analysis. Rerun with an empty HOME to avoid a prior verified game cache.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rival_join.py) · [Tests](../../tests/test_rival_join.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_join next
taskset -c 0 .venv/bin/python -m scripts.continual.rival_join earlier
taskset -c 0 .venv/bin/python -m scripts.continual.rival_join witness next
taskset -c 0 .venv/bin/python -m scripts.continual.rival_join witness earlier
taskset -c 0 .venv/bin/python -m scripts.continual.rival_join_score next
taskset -c 0 .venv/bin/python -m scripts.continual.rival_join_score earlier
taskset -c 0 .venv/bin/python -m scripts.continual.rival_join_score summary
.venv/bin/python -m pytest -q tests/test_rival_join.py
```
