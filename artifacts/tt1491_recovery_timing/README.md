# Shifting pan earlier did not move the arm when it lagged most

Across 82 distinct [historical replies](../tt1430_mixed_cuts/README.md) and 14 continuing replies from the [TT1451 incumbent](../tt1451_sweep_games/README.md), 41 began the swing with at least 0.10 radians between the pan encoder and its target. Advancing the turn over the last six preparation controls changed the command on 34 of these 41. **The actual pan angle at swing onset was identical on all 41.** In the other 55 cases, onset pan changed by more than 0.001 radians on 33. The cutoff was chosen after inspecting both sets.

| Continuing replies | Large gap | Smaller gap | Median ticks from previous arm contact to onset, large / smaller | From rival contact |
|---|---:|---:|---:|---:|
| TT1430 | 12/36 | 34/46 | 75 / 83 | 19 / 24 |
| TT1451 | 1/5 | 5/9 | 76 / 80 | 17 / 21 |

These times suggest less preparation time on high-gap shots. The observations cannot separate recovery from incoming speed, location and other changes. An earlier effort increase can leave the encoder unchanged when the drive is already at its limit. [TT1433](../tt1433_actuator_response/README.md) measured this near impact. This experiment measures position during preparation and does not measure force.

## Isolated timing comparison

The [runner](../../scripts/experimental/tt1491_recovery_timing.py) took up to 0.35 normalized rate in the net direction of preparation from each of the first six swing commands and added it six ticks earlier, respecting both signed command limits. Delay reverses this shift. The referee checked equal joint targets at +6. Subsequent commands stayed fixed. The table shows legal returns, with gains and losses against the prior in parentheses.

| Timing | TT1430 / 82 | TT1451 / 14 |
|---|---:|---:|
| Prior | 46 | 6 |
| Earlier pan | 41 (+0 −5) | 4 (+0 −2) |
| Later pan | 35 (+1 −12) | 7 (+1 −0) |
| Earlier wrist bend | 44 (+1 −3) | 6 (+0 −0) |
| Later wrist bend | 45 (+1 −2) | 6 (+0 −0) |
| Earlier both | 41 (+1 −6) | 4 (+0 −2) |
| Later both | 35 (+2 −13) | 6 (+0 −0) |

Even picking the best variant separately for each shot only saved three of the 36 historical faults and one of the eight newer faults. The one TT1451 save came on launch 13774 with a small initial pan gap. Later pan raised its forward departure speed from 2.02 to 2.48 m/s. Retain the incumbent.

The [new cuts](../tt1490_recovery_cuts/summary.json) replay the original native point through six controls before swing onset. The [TT1432 referee](../tt1432_long_cut/README.md) matched baseline awards, contacts and separation velocities on all 96 shots where applicable. The intervention uses future timing and archived actions for diagnosis. The camera and online feedback were not regenerated after edits. No deployable trigger, independent fresh starts or streak estimates.

[Protocol](protocol.json) · [Per-shot results](summary.json) · [New cut builder](../../scripts/experimental/tt1490_recovery_cuts.py) · [Tests](../../tests/test_tt1491_recovery_timing.py)

From the repository root, use the stored cuts to repeat the timing comparison.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1491_recovery_timing
taskset -c 3 .venv/bin/python -m pytest -q tests/test_tt1491_recovery_timing.py
```

A regenerated cut summary contains new CPU timing and therefore a different hash. To reproduce the sealed timing comparison, use the archived cuts. To enroll a re-run after rebuilding, use a fresh output path for TT1491 and its protocol.
