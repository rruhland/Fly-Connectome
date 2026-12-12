# Earlier warnings from optical drift and blade lag

On 51 historical TT1605 and TT1652 follow-ups from 23 launches, the new frozen warning caught 19 of 23 faults and flagged seven of 28 wins. Frozen [TT1546](../tt1546_early_alert/README.md) caught 16 and flagged ten. The AUC gain was .090, with a 95% percentile interval of [.017, .171] across 4,000 paired resamples of whole launches. The warning passed its [historical screen](protocol.json). Keep the current player. Choosing an effective response remains difficult.

| Predictor | TT1605 AUC | TT1652 AUC | Pooled AUC | Faults flagged | Wins flagged | Brier |
|---|---:|---:|---:|---:|---:|---:|
| TT1546 +6 | .735 | .695 | .727 | 16 | 10 | .212 |
| History +6 | .833 | .759 | .817 | 19 | 7 | .177 |
| Without drift | .841 | .754 | .815 | 18 | 5 | .179 |
| Without blade lag | .773 | .807 | .787 | 15 | 9 | .192 |
| Without bounce correction | .811 | .770 | .800 | 17 | 7 | .180 |
| Original kernel width | .833 | .733 | .784 | 17 | 7 | .190 |
| History +4 | .886 | .749 | .808 | 18 | 7 | .175 |
| TT1546 +6 online | .735 | .743 | .747 | 16 | 9 | .205 |
| History +6 online | .818 | .786 | .821 | 18 | 7 | .173 |
| Shuffled practice rewards | .538 | .503 | .525 | 11 | 11 | .276 |
| TT994 correction offer +10 | .655 | .807 | .727 | 17 | 8 | .275 |

The original optical projection sometimes extended a descending track straight through the table when the latest estimate was already below the bounce plane. Eighteen held shots had an estimated height under .68 m at the receive line on at least one of the first seven samples. The new estimate treats a late descending sample as bouncing now. It projects lateral position, height, arrival time and vertical velocity and keeps horizontal velocities. Drift is the difference between the latest projection and the mean of the first three, aligned to the onset clock. A [calibrated arm](../tt1065_rotary_transfer) maps joint references and encoder angles to blade position and face normal. Their difference measures tracking lag.

The new readout uses a Gaussian kernel of width two, ridge .35 and a prior fault probability of .5. The threshold is strictly above .5. Brier scores clip to the unit interval. Ranking uses raw scores. No reference rollout, future packet, outcome or court state enters an observation. The no-drift version retains the onset side convention. Its similar AUC and fewer false alarms leave little evidence that optical history itself matters. The comparison also changes feature scales, kernel width, and the coordinates of the arm signal.

Feature and width exploration used the 165 TT1546 cases through TT1543. Both later panels used the same earlier practice set. All 55 training launches and measured release fingerprints were disjoint from both panels. Each online variant independently added completed outcomes from its own panel. All observations come from the ordinary player. The +4 version gives another two controls, about 33 ms. The late binary comparator and other secondary variants were diagnostic.

[Scores and per-shot predictions](summary.json) · [Runner](../../scripts/experimental/tt1730_approach_history.py) · [Tests](../../tests/test_tt1730_approach_history.py) · [Physical alternatives](../tt1731_warning_actions/README.md) · [Choice learning](../tt1732_history_choice/README.md)

To reproduce from the repository root with the saved protocols, run these commands.

```bash
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
.venv/bin/python -m scripts.experimental.tt1730_approach_history run
.venv/bin/python -m scripts.experimental.tt1731_warning_actions
.venv/bin/python -m scripts.experimental.tt1732_history_choice
.venv/bin/python -m pytest -q tests/test_tt1730_approach_history.py
```
