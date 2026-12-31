# CL2120 · The earlier online arm reached median 11

**Retain the [CL2095](../cl2095_rally_continuation/README.md) player as the online reference.** It passed two returns in 20 of 24 fresh complete matches and reached ten in 13. Its median was 11 on this panel, following nine and eight in [CL2100](../cl2100_rally_random/README.md) and [CL2109](../cl2109_rally_boundary/README.md). The same learner did all three. A better result on this sample does not establish an algorithmic improvement. The [low transfer](../cl2117_low_return/README.md) passed two once more but lost 38 total returns and fell to median 8.5. No player met the 30 or 100 goals.

## All matched games

These are strict [CL2098](../cl2098_new_matches/README.md) synthetic launches in native physics. Twelve compact and twelve lateral. All three roles locked before drawing. Same public cue, stereo and overhead observation pipeline and physically reactive TT2260 opponent. Both online policies keep learning across all starts. Independent native and public reissue completed for all 72 matches. No uncovered observations. The order of the scores matters since each panel has a single continuing history.

| Player | Median | >2 | ≥10 | ≥30 | Zero | Best | Total | Opponent replies | Games with overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [Earlier online](panel-reference.json) | 11 | 20 | 13 | 1 | 0 | 30 | 274 | 274 | 0 |
| [Low transfer online](panel-carry.json) | 8.5 | 21 | 11 | 0 | 0 | 22 | 236 | 236 | 0 |
| [Low transfer frozen](panel-frozen.json) | 8 | 20 | 9 | 2 | 0 | 35 | 286 | 286 | 2 |

```text
Earlier    13  4 30  3  9 12  5  4 28 28  2  2 12 11  2  9 14 13 11 13 17  8  2 22
Low online  7 14  6  3 14 15 15  4 17 21  2  6  8 10  2  9  5  8 13 11 22 14  2  8
Low frozen  7 30  8 28 11  3 19  4 28 24  2 35 27  3  2  9  3  6  8  7 10  8  2  2
```

* Each role had 26 serves, with two initial opponent failures to feed and no loss of points or credit on service. Every match ended in an arm fault. Opponent substitutions were six, five and five in table order. Every legal shot received a reply. On the earlier player, 250 consecutive incoming rally changes had median absolute differences 26.8 cm laterally, 28.5 cm in depth and 1.34 m/s in longitudinal speed. Median interval 1.75 s. 152 moved over 20 cm across the table, 137 over 25 cm in depth, and 151 changed speed by over 1 m/s. This does not test every reachable arrival or real camera tracking.
* Low online vs earlier. Eight longer, ten shorter, six ties. −16 in the first half, −22 in the second, −48 omitting the best improvement. Four newly reached ten and six fell below. The new drive earned 16 of its 17 uses, with 15 wins on the next reply. The other low approach failed. Compared with 16 of 20 before, the raw low success fraction rose. The earliest diverging actions did not immediately flip a single award. Later arrivals and memory changed. Seven rejoin and six high forehand misses still ended more than half the matches. Do not infer causal improvement from the local fraction.
* Against the frozen transfer median rose by half a point but the total fell 50 and by 62 omitting the best change. All 21 transferred low movements and all their successors were legal when frozen. The [independent spacing check](clearance-frozen.json) found opponent paddle and table overlap in games 18 and 22, worst 5.05 mm. Counting only up to the first overlap leaves the same scores. **Frozen fails the physical criterion**. Its comparison is descriptive only.
* Meanings differ for issued and measured motion. Earlier vs low online, issued jerk per speed 2,135 vs 2,156, measured 942 vs 947 at measured RMS speeds 1.45 vs 1.43 rad/s. On the shared machine 5,470 of 31,162 earlier reads exceeded the control deadline, 99th percentile 79.3 ms. Low online 5,730 of 27,106 with 99th percentile 91.0 ms. Physics used simulated time. No real-time, measured qualification, real arm or coverage certification. Recorded play, proof and score counters total 2,459 CPU seconds excluding some preparation and repeated warmup.

[Locked comparison](new-matches-lock.json) · [Launches](new-matches.json) · [Proof of earlier scores](reference.json) · [Online transfer](carry.json) · [Frozen transfer](frozen.json). Independent proof caches are keyed by history and dependencies. The cut tapes contain diagnostic state and cannot be used by the player.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/low_matches120.py) · [Tests](../../tests/test_low_matches120.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.low_matches120 seal
taskset -c 0 .venv/bin/python -m scripts.continual.low_matches120 play
taskset -c 0 .venv/bin/python -m scripts.continual.low_matches120_audit carry
taskset -c 0 .venv/bin/python -m scripts.continual.low_matches120_audit frozen
taskset -c 0 .venv/bin/python -m scripts.continual.low_matches120_audit reference
taskset -c 0 .venv/bin/python -m scripts.continual.low_matches120_score
.venv/bin/python -m pytest -q tests/test_low_matches120.py
```
