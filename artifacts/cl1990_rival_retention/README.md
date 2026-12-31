# CL1990 · Does carrying information across starts make a difference?

On the [CL1986](../cl1986_rival_random/README.md) launches, the later [settle movement](../cl1987_rival_settle/README.md) finished at **median seven with carry, four with reset, four frozen**. Replaying the resets attributes some of the benefit to earlier matches, though the size of the benefit is uncertain. Almost all games ended in the same place when starting over with an uncalibrated optical gain.

| Learned preparation | Optical estimates | Above 2 | ≥10 | Total | Median | Best |
|---|---|---:|---:|---:|---:|---:|
| High | Frozen | 15 | 1 | 107 | 4 | 18 |
| High | Reset each game | 15 | 4 | 120 | 4 | 13 |
| High | Carried | 18 | 7 | 149 | 4.5 | 16 |
| Settle | Frozen | 18 | 5 | 139 | 4 | 17 |
| Settle | Reset each game | 18 | 6 | 166 | 4 | 25 |
| Settle | Carried | 20 | 8 | 181 | 7 | 17 |

The high movement gained 29 over reset, 15 without its largest gain. Four games lengthened and three shortened. Settle gained 15 over reset, **one** without its largest gain. Four games lengthened and two shortened. All four direct saves and zero losses for each comparison were measured at the first different action on identical arrivals. Against frozen, carrying with settle lengthened seven games and shortened none. It was better by 42 overall, 28 without its best change. Reset can learn within each game. Frozen has the same acquired motor. These are optical gain writes from chronological public observations in native simulation. They say little about retention under a new body or an unsupported camera.

Of the 72 extra game trajectories, the public reset or frozen controller made the very same requests on 38, including every optional lens request. We played each of the other 34 from the beginning. Each control's own memory and every score was reissued and separately replayed in native physics. No zero, no missed reply, at most two fallback placements per player. Views include the extra overhead lens and assisted ball packets. This is a scoring and learning test. CL1995 found a clearance discrepancy on one of the original settled game's movements, so a native score cannot certify physical clearance.

[High reset](highreset.json) · [Settle reset](settlereset.json) · [Settle frozen](settlefixed.json) · [Scoring](../../scripts/continual/rival_retention_score.py)

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rival_retention.py) · [Tests](../../tests/test_rival_retention.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_retention highreset
taskset -c 0 .venv/bin/python -m scripts.continual.rival_retention highreset verify
taskset -c 0 .venv/bin/python -m scripts.continual.rival_retention settlereset
taskset -c 0 .venv/bin/python -m scripts.continual.rival_retention settlereset verify
taskset -c 0 .venv/bin/python -m scripts.continual.rival_retention settlefixed
taskset -c 0 .venv/bin/python -m scripts.continual.rival_retention settlefixed verify
taskset -c 0 .venv/bin/python -m scripts.continual.rival_retention_score
.venv/bin/python -m pytest -q tests/test_rival_retention.py
```
