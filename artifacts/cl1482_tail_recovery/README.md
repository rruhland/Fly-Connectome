# CL1482 · Slowing the final approach to home preserved 14 replies but missed the bounce opening

[Protocol and control correction](PROTOCOL.md) · [Native replay](../../scripts/continual/tail_recovery.py) · [Traces](traces.json.gz) · [Scoring](../../scripts/continual/tail_recovery_score.py) · [Results and pins](results.json) · [Tests](../../tests/test_tail_recovery.py)

**Reject terminal braking as a direct source of bounce practice.** Both changes retained all 14 previously paid replies in 17 native recoveries. The number of active windows within eight counts per write rose from four to 235 or 421. Neither change covered even one complete opening or first reversal request on the simulated bouncing panels. The feedback arm also produced substantially more measured reversals.

## What changed in table play

Replay the first stroke from launch with native physics and the actual opponent of the [CL909](../cl909_intercept_games/README.md) and [CL914](../cl914_stroke_replication/README.md) development histories. Use the original recovery onset. Preserve pan and roll. Each pitch joint returns at its usual rate until 34 encoder counts (2.99°) from home. From there change the reference every other exchange, closing half the remaining error up to eight counts. The feedback condition additionally uses the measured tracking error and motion over the preceding 33 ms. It can reverse. Both stop immediately at the original next cue. The actuator remains the native simulated table arm.

The CPU limit ended the alternating roster at CL909 starts 0–8 and CL914 starts 0–7. Prior control replay on start zero of both archives verified the original recovery and second award. On all branches maximum encoder or reference discrepancy through recovery onset was 2.45 × 10⁻¹⁴ rad or less. At the next cue reissue the recorded stroke on the 14 previously successful approaches. End at the second paid reply, retaining the actual changed arm state. All succeeded with both interventions. Three earlier failures were checked only to the cue. Fixed cue times and continuation cannot estimate new saves, changes to incoming perception or full-game retention.

| Per recovery, five axes | Original | Simple | Feedback |
|---|---:|---:|---:|
| Mean ticks outside 1° of home | 19.82 | 20.06 | 20.82 |
| Worst axis error at cue, degrees | .0291 | .0291 | .0947 |
| Mean measured turns | 13.12 | 12.65 | 22.65 |
| Measured RMS speed, rad/s | 1.773 | 1.718 | 1.737 |
| Mean measured travel, rad | 1.884 | 1.832 | 1.989 |
| Measured jerk / speed, s⁻² | 1,645 | 1,620 | 1,824 |
| Issued jerk / speed, s⁻² | 3,417 | 3,500 | 3,490 |

Neither intervention lost readiness at the cue or four ticks earlier. The minimum time continuously within 1° before the cue was 21 ticks in all conditions, median 59. This is measured posture only. Turns require two adjacent opposite changes above .001 rad. Mean issued turns stayed at .18 in all arms. Alternating holds between terminal writes conceal issued reversals from this adjacent-tick measure. Third differences retain the incoming two positions and use the same native 60 Hz clock for each arm.

## Which receipts transfer?

Use the [CL1480](../cl1480_recovery_scale/README.md) test. For each target window seek a single donor matching all nine pitch increments within two counts each. The next column of each comparison adds the nine encoder changes. The strictest also checks the intermediate applied reference and preceding measured increment. Cells report counts in that order. No amplitude scaling. The first target window has no preceding sample and cannot qualify for the last check.

| Active target | Original | Simple | Feedback |
|---|---:|---:|---:|
| Desk 41–50, 153 windows | 7 / 0 / 0 | 32 / 12 / 7 | 45 / 15 / 7 |
| Desk 51–58, 144 | 17 / 0 / 0 | 37 / 15 / 9 | 46 / 16 / 9 |
| CL1442 original, 571 | 1 / 0 / 0 | 13 / 2 / 2 | 32 / 8 / 1 |
| CL1442 livelier, 833 | 0 / 0 / 0 | 1 / 1 / 1 | 2 / 1 / 1 |

Only one Desk opening window on build 7 matched requests and encoder changes for each intervention, zero with the prior requirement. No Desk first reversal matched both. On three-interval holds with measured travel the archive had 2 / 5 / 4 / 0 strict matches in row order. The modified recoveries had none. Active donor windows staying within eight counts per 33 ms increment numbered 4/92, 235/311 and 421/497. Overlapping windows and repeated seeds are descriptive.

**The elbow was missing even in isolation.** In an [exploratory relaxation](FOLLOWUP.md) of the command check, consider the first three issued increments at each activation. Feedback recovery covered wrist flex alone for 32/32 on each surface, shoulder alone for six and seven, and elbow alone for zero on each. Elbow also missed all 26 and 29 first measurable reversals. Even discarding signs on all three axes covered just 12 and nine of the 126 opening windows per panel. The home pose places shoulder and elbow near their lower stops. Check small movements away from home with the required elbow reversal before adapting an inverse. [Code](../../scripts/continual/tail_recovery_direction.py) · [Relaxed comparisons](direction.json)

## Verification

Run from the checkout with the public Git object and archived results. The scoring commands validate the saved inputs and rebuild the summaries, including a separate vector reconstruction of all terminal references against joint limits. Five tests passed.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_tail_recovery.py
.venv/bin/python -m scripts.continual.tail_recovery_score
.venv/bin/python -m scripts.continual.tail_recovery_direction
```

In a separate checkout without CL1482 outputs, run `MUJOCO_GL=egl PYOPENGL_PLATFORM=egl taskset -c 4 .venv/bin/python -m scripts.continual.tail_recovery` on one available core, then the two score commands with `--record`. The cutoff is CPU dependent. Native Python CPU 123.10 s (128.20 s including child work and interpreter), main score 1.37 s, direction check 1.50 s, separate main verification 2.20 s. Initial unchanged-control run used approximately 16 s before correcting the award horizon from 68 to 90 ticks. Tests, inspections and imports excluded from component times. No parameter fitting, device access or physical performance claim.
