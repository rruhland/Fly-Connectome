# CL023 · Learned timing transferred better than the timing correction

[Plan](PROTOCOL.md) · [Additional trials](../../scripts/continual/latency_transfer.py) · [Scorer](../../scripts/continual/latency_score.py) · [All decisions](results.json) · [Sources](cases.json)

**Stop advancing this stroke in response to detected delay.** After one encoder reading the learned observer recognized the two timings with 90.1% accuracy on the original 142 cases and 89.3% on 61 other rapid arrivals. The simple movement rule achieved 54.2% and 54.1%. Accurate diagnosis helped preserve the nominal returns. It failed to justify advancing the stroke on the later delayed arrivals. Even providing the correct timing lost two more than it gained there.

Each column pair uses the same releases twice, with the usual initial command and with one empty tick at the start of the stroke. Counts are legal single returns under isolated simulation. The comparison uses an unchanged TT2051 movement on every commitment, including the high approaches. Use [CL022](../cl022_latency_memory/README.md) for switched blocks with memory across shots.

| Timing rule | Earlier recognition | Earlier usual / delayed out of 142 each | Later recognition | Later usual / delayed out of 61 each |
|---|---:|---:|---:|---:|
| Leave unchanged | 50.0% | 84 / 72 | 50.0% | 16 / 16 |
| Advance after first command | 50.0% | 80 / 85 | 50.0% | 12 / 14 |
| Supplied timing | 100% | 84 / 85 | 100% | 16 / 14 |
| Full response model | 90.1% | 84 / 83 | 89.3% | 16 / 14 |
| Earlier wins only | 90.5% | 83 / 84 | 88.5% | 16 / 14 |
| Earlier faults only | 88.4% | 84 / 83 | 87.7% | 16 / 14 |
| Rotated readings | 43.7% | 80 / 74 | 53.3% | 15 / 16 |
| Ordinary movement alone | 89.8% | 83 / 82 | 88.5% | 16 / 14 |
| Simple joint increment | 54.2% | 82 / 85 | 54.1% | 12 / 14 |

CL022 trained on 133 approaches from 36 launches, then tested on another 59 launches. The 61 additional arrivals here came from 33 further launches. Earlier and later wins are not independent streak samples. The delay was applied only at stroke onset. In the later panel, unchanged movement gained four and lost four when delayed. On these delayed arrivals the learned rule gained one and lost three versus leaving the commands alone. The informed rule gained two and lost four. The 30 fast arrivals accounted for all of the learned rule's net loss across both settings plus one, with 12 successes across both runs vs 15 unchanged. No need for additional hold practice or complementary success and failure updates was demonstrated.

For the later panel the same initial action is issued before selecting either continuation. The simple comparator estimates the next increment halfway between the previous observed angle change and the scheduled reference change, comparing against the same estimate with no command. The full scale is 5.2 rad/s, yielding 4.16 rad/s at the 0.8 command limit. An initial check used 4.16 for both, stopped before saving or scoring, then ran with the corrected units. All 34 known low-ball outcomes matched at nominal timing. Capture used 16.88 CPU seconds on the successful run.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# Optional regeneration of 61 × 4 later trials
# .venv/bin/python -m scripts.continual.latency_transfer
.venv/bin/python -m scripts.continual.latency_score
.venv/bin/python -m pytest -q tests/test_latency_transfer.py
```
