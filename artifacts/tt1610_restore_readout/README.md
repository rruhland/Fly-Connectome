# TT888 recovered the two TT892 wins but displaced a mixed-game win

The same controller recovered both [TT1580](../tt1580_opening_roster/README.md) losses on launches 8867 and 12156, kept all 31 rapid-game wins and lost launch 10912 on the original TT994 roster. **Keep TT994 prior as the default.** The [protocol](protocol.json) required zero displaced wins across all groups.

| First playable opening | Games | TT994 prior | Restored | Changed | Saved | Lost |
|---|---:|---:|---:|---:|---:|---:|
| Rapid TT1366, TT1451 and TT1255 | 32 | 31 | 31 | 5 | 0 | 0 |
| TT478 on TT892 | 24 | 22 | 24 | 3 | 2 | 0 |
| TT478 on TT872, training | 24 | 22 | 24 | 3 | 2 | 0 |
| TT957 practice deck on TT1301 and TT1395 | 20 | 18 | 18 | 4 | 0 | 0 |
| Original mixed TT994 | 24 | 24 | 23 | 2 | 0 | 1 |

All three affected TT872 openings were in [TT886 training](../tt886_intervention_credit/protocol.json). The TT892 examples were inspected before this experiment. The 48/48 result combines those two groups and measures isolated historical openings. No continuation or generalization claim.

## What changed

Start every approach with the identical frozen TT994 prior endpoint. At construction, give the ordinary movement the [TT888 motor](../../scripts/experimental/tt888_direct_credit.py) in place of its TT848 parent. Keep the newer TT994 skills, timing and vision. The earlier rule uses the current optical estimate, encoder feedback, reference and ongoing stroke at control ten to estimate edge, short and long risks. Its learned preference selects one correction to center, lift or brake. No roster, outcome, launch ID or simulator state enters this decision. The unusual-shot reflex stays off in both players.

[Screening](screen.json) found 17 changes at control ten. All 17 were replayed with live vision for both players. Reissuing the resulting commands reproduced the native events. Replacing the frozen memory with the per-game memories used in TT1580 reproduced all active commands on each observed stream. The other 107 openings matched the archive for both players.

| Launch | Adjustment | Forward exit speed, m/s | Vertical exit speed, m/s | Result |
|---|---|---:|---:|---|
| [8867](native-8867.json) | Center | 0.80 → 3.82 | −3.49 → 3.17 | Saved |
| [12156](native-12156.json) | Brake | 5.19 → 4.62 | 3.54 → 3.36 | Saved |
| [10912](native-10912.json) | Center | 3.72 → 3.38 | 3.17 → 3.00 | Lost |

The earlier diagnosis holds. Restoring TT888 reproduced the three TT892 decisions, predicted margins and signed active commands exactly. The name of the center adjustment describes its aim. On 8867, distance from the racket center to the recorded contact location actually rose from 74.8 to 75.6 mm. On 10912 it rose from 75.6 to 76.0 mm and lateral exit speed increased from 0.67 to 1.12 m/s.

The first witness attempt compared preparatory commands after stroke expiry to an isolated hold and stopped on 2871 before saving a result. The corrected check compares commands during the active window and separately reissues both the original continuation and zero increments after expiry. Both gave the same event digest through the opening decision for all 17 cases.

[Constructor and screen](../../scripts/experimental/tt1610_restore_readout.py) · [Witness](../../scripts/experimental/tt1611_readout_witness.py) · [Results](summary.json) · [Tests](../../tests/test_tt1610_restore_readout.py)

Run the tests against the saved files. Regenerate in a clean copy without the new artifact directory because timing metadata affects downstream hashes.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1610_restore_readout design
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1610_restore_readout screen 2
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1611_readout_witness 2
taskset -c 2 .venv/bin/python -m pytest -q tests/test_tt1610_restore_readout.py
```
