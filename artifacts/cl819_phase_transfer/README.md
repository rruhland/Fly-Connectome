# CL819 · A shared response model predicted the first desk movements worse on all 24 histories

[Preregistered protocol](PROTOCOL.md) · [Replay and score](../../scripts/continual/phase_transfer.py) · [Inputs and results](results.json) · [Independent checks](../../tests/test_phase_transfer.py)

**Stop before changing actions.** The first five eligible desk predictions had .1816° mean absolute error after a table game versus .0466° starting fresh. On returning to eight held-out table games, desk experience improved three and hurt five. Error fell by .0019° on average and rose by .0068° after removing the strongest gain. Switching which joint received each lesson produced nearly identical average error.

These are predictions on recorded public commands in simulation. The table actions came from active games, but the new model never chose a shot. This study establishes neither active retention nor readiness for a physical trial.

## First five supported intervals

Each number is mean absolute error in degrees across shoulder, elbow and wrist. A supported interval has at least one nonzero reference change in its eight-interval history. When fewer than five exist, use all available. Scores average within each history before averaging across groups.

| Incoming information and updates | First desk offer | Second desk offer | Return to table |
|---|---:|---:|---:|
| Carry and update | .1816 | .1618 | .3893 |
| Discard the latest transfer and update | .0466 | .3744 | .3912 |
| Carry, then freeze | .1860 | .1639 | .3929 |
| Rotate transferred axes and update | .1871 | .1783 | .3892 |
| Transfer confidence only and update | .0470 | .3868 | .3905 |
| Pool the three joints and update | .1363 | .1348 | .3851 |
| Start fresh and update | .0466 | .0819 | .3125 |
| Predict zero displacement | .0774 | .1266 | 1.4442 |

Reset discards the table game before first desk play. Before second play it discards the first desk exposure and recovery while keeping that game. On returning to the table it removes all desk writes while keeping the original game. Confidence retains the new design matrix with labels predicted by the earlier model. The pooled control uses one ridge prior shared by the three axes. All controls receive identical commands and outcomes.

First play and recovery reduced error on every second offer relative to keeping the original table prior alone. Starting fresh still had half the error of carrying everything. Carry also missed the 10% requirement against both frozen and rotated on this transition. **No transition passed the registered test.**

| Stage | First supported interval, carry / reset | All supported intervals, carry / reset | Supported / recorded |
|---|---:|---:|---:|
| First offer including preparation | .1154 / .0000 | .3115 / .0660 | 1,160 / 2,520 |
| Second offer | .0797 / .1763 | .1816 / .3374 | 951 / 1,776 |
| Return to table | .1663 / .2127 | .7123 / .7413 | 685 / 1,366 unique |

The first window can cover preparation or motion after earlier writes. The missed follow-up 81422 had two supported intervals from preceding recovery and no new reference change. All other stages and offers had at least five. The table totals in the JSON include each game under three priors. Its scores group the three by held-out game.

## One response state across two clocks

Use each of 24 [CL651](../cl651_fresh_motion/README.md) carry games once as the source for an independent replay. Pair in archive order with one eligible [CL807](../cl807_scene_ready/README.md) bank preparation and first offer, then its [CL814](../cl814_second_drop/README.md) supervised return and carry continuation. Exclude the four additional held descents. Cycle the eight [CL710](../cl710_return_labels/README.md) baseline games three times, with no shared launch IDs between source and return. Held out here means unseen by this forward fit. The historical players had their own practice and assistance, including CL710's CL651-derived table prior. The sequence of records is constructed. No inference of a common physical apparatus across the switch is justified.

One 16-dimensional ridge system per axis predicts displacement over 1/30 s. Each native interval contains two successive 60 Hz changes to the actual bounded reference. Convert a normalized action to radians at 5.2/60, clip the reference to the joint stops, verify the next reference, then express the change in degrees. Enter the last eight first-slot changes followed by eight second-slot changes. A 30 Hz desk interval has one issued change and an empty second slot. Round the recorded positions to encoder counts before differencing, checking the public encoder wherever stored. No fabricated intermediate read. Clear short histories at a table point or apparatus change and preserve them throughout the continuous desk records.

Start with .25 diagonal precision on the [CL814](../../scripts/continual/motion_credit.cjs) response prior and zeros for the second slot. Learn displacement from delivered increments. The old table inverse that predicts a command from a requested effect has different inputs and labels. Its statistics never enter this fit. Predict each interval from earlier rows only, including holds, then add its normal equations. The second-slot coefficients remain coupled to first-slot changes through their common table covariance. Tests verify exact equivalence of eight-dimensional desk updates after eliminating the second slot by a Schur complement.

## Scaling and timing checks

Median sums of squared design entries were 4,451.6 and 4,010.3 degree² in the two source table slots versus 443.4 for all desk evidence. An additional diagnostic found that conditioning the first slot on the second left just 238.2 degree² of median precision above the ridge. Correlated commands within pairs limit how much independent evidence the first slot supplies.

Rescaling both table features and labels by .176998, the ratio of nominal bounds .703125° and .8 × 5.2/60 radians converted to degrees, reduced the table contribution to the normal equations by a factor of about 32. First desk error remained .0927° versus .0466° reset. Second desk error dropped to .0429° but freezing scored .0433°. The table comparison reversed to .4012° versus .3992° reset. Starting each pair one native tick later at the original scale also reversed it, .3838° versus .3808°. Neither sensitivity met the cross-task criteria.

**Post hoc baseline.** At the second native write the intermediate encoder reading is already available. Holding that reading produced .7705° error on the first five supported intervals. Extrapolating its difference from the preceding reading once gave .1099°, well below .3893° carry. On the very first supported interval extrapolation lost, .2599° versus .1663°, and over the full table records it won, .2288° versus .7123°. The desk lacks this intermediate reading. A future model should test how much the latest measured motion explains before crediting earlier commands.

## Reproduction

Use the repository environment with NumPy 2.5.4 and one numerical thread. A complete three-panel run used 1.98 CPU seconds. An independent regeneration matched the saved report exactly and six focused tests passed. No simulator import or real device.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m scripts.continual.phase_transfer
.venv/bin/python -m pytest -q tests/test_phase_transfer.py
```
