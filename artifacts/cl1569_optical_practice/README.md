# CL1569 · Which lessons determined the decision to act?

[Protocol](PROTOCOL.md) · [Acquisition and controls](../../scripts/continual/packet_radius_practice.py) · [Results](results.json) · [Tests](../../tests/test_packet_radius_practice.py)

Use the same camera histories and [CL1565](../cl1565_optical_uncertainty/README.md) native evaluations. Every condition chooses between exactly the same two responses on each approach. Keep the original rolling learner and stored motor fixed across conditions. Change only what the extra optical check learned. Lock the prefix lengths, control transformations and decision rule before the CL930 native results. No new game, policy search, teacher or simulated trajectory in the actor.

**Carrying history made the check available much earlier.** Carrying experience between starts from zero yielded 51 nominal and 49 stable returns across 73 approaches, compared with 47 and 45 when clearing the extra learner at every game. Both kept all prior rolling wins. Prior practice increased the totals again to 54 and 53. Continuing to update after that practice made no difference to any selected response.

**Availability accounts for the observed advantage over reset.** The rank rule needs nine prior lessons before it can act. The learner starting empty and retaining lessons had a usable radius on 70 of 73 decisions (46 of 48 original, 24 of 25 transfer). Resetting each game left only eight (four and four). On those eight the responses agreed exactly and each rescued 9405. All four additional gains occurred where resetting made the rule unavailable. These comparisons give no evidence that a larger history improves decisions once both learners can act.

The first group covers the 48 CL1561 approaches. Transfer covers 25 CL930 and CL1102 approaches. Changed counts use of the raw response. Different counts decisions differing from full frozen practice, including changes in either direction.

| Extra practice | Changed | Different from 93 | Nominal / stable | Transfer changed | Different from 93 | Nominal / stable |
|---|---:|---:|---:|---:|---:|---:|
| Rolling | 0 | 9 | 30 / 28 | 0 | 6 | 16 / 16 |
| Always raw | 48 | 39 | 34 / 32 | 25 | 19 | 21 / 21 |
| Freeze after 0 | 0 | 9 | 30 / 28 | 0 | 6 | 16 / 16 |
| Freeze after 23 | 4 | 5 | 31 / 29 | 3 | 3 | 19 / 19 |
| Freeze after 46 | 7 | 2 | 32 / 31 | 3 | 3 | 19 / 19 |
| Freeze after 69 | 9 | 0 | 33 / 32 | 6 | 0 | 21 / 21 |
| Freeze after 93 | 9 | 0 | 33 / 32 | 6 | 0 | 21 / 21 |
| 93 and updating | 9 | 0 | 33 / 32 | 6 | 0 | 21 / 21 |
| Updating from zero | 4 | 5 | 31 / 29 | 5 | 1 | 20 / 20 |
| Reset each game | 0 | 9 | 30 / 28 | 1 | 5 | 17 / 17 |
| Learn radius only | 8 | 7 | 33 / 31 | 6 | 2 | 20 / 20 |
| Intercept and radius | 11 | 4 | 33 / 32 | 4 | 2 | 20 / 20 |
| Rotate practice residuals | 10 | 1 | 33 / 32 | 4 | 2 | 20 / 20 |
| Fixed unit radius | 22 | 15 | 34 / 32 | 13 | 7 | 21 / 21 |

With 23, 46, 69 and 93 sequential lessons, the learned error radii were 2.878, 1.960, 1.640 and 1.640. The last two snapshots agreed on all 73 responses. These nested observations describe one sequence. They do not establish a minimum practice requirement.

The intercept-only predictor and the rotated practice residuals matched all original award totals and trailed by one on transfer. Their radii were 1.815 and 1.848. Learning only a radius gave 2.261. The fixed unit radius required no extra labels, made 35 substitutions instead of 15 and displaced one nominal and stable win. It gained one additional net nominal return and tied stable awards. Unconditional raw displaced two of each. None of the other controls displaced a rolling award. The preregistered evidence requirement for conditional calibration failed.

The useful distinction is between practice that changes a later choice and updates that only change a coefficient. A future complete-game comparison should measure carry from zero against per-game reset and the simple label-free check, counting starts before the check first acts. Matched choices here preserve the original earlier observations. They cannot demonstrate a lasting change to the sequence of opponents or to the final score.

## Reproduce

With the CL1565 environment, analysis used 2.93 CPU seconds after import.

```sh
taskset -c 1 .venv/bin/python -m scripts.continual.packet_radius_practice
taskset -c 1 .venv/bin/python -m pytest -q tests/test_packet_radius_practice.py
```
