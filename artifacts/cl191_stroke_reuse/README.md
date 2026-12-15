# CL191 · Practice added legal strokes on one panel, online updates lost returns

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/stroke_reuse.py) · [Native trial](../../scripts/continual/reuse_trial.py) · [Reconstruction](../../scripts/continual/reuse_score.py) · [Results](results.json)

From [CL190](../cl190_native_roll/README.md) retain the first stable capped swing for each of 13 and 15. Both reproduced their commands to 1e−12 and passed all nine offsets on the original launch. Test the compact motor on 32 different launches, one earned shot per launch. The input is the forecast at the public cue, plus reference and clock for issuing direct joint increments. Mirror the action when the projected side changes. The adapted variant shifts the clock and wrist roll. No search at execution.

| Motor or hindsight union | Earlier 22, legal / all heights | Separate 10, legal / all heights |
|---|---:|---:|
| Original TT2051 | 2 / 1 | 2 / 0 |
| Early CL161 pan | 6 / 1 | 1 / 1 |
| Stroke from 13 adapted | 5 / 1 | 0 / 0 |
| Stroke from 15 adapted | 7 / 1 | 1 / 1 |
| Either fixed stroke | 11 / 5 | 1 / 1 |
| Either adapted stroke | 10 / 2 | 1 / 1 |
| Pan or either adapted stroke | 12 / 3 | 1 / 1 |

On the first panel, either adapted stroke gained six legal opportunities and lost two compared with pan. On the second they covered exactly the same single legal return as pan, case 150. The stock policy covered two other arrivals. Even an ideal selector over the three allowed choices could not gain over pan there.

| Chosen-action policy | First 4, A / B | All legal, A / B | All heights, A / B |
|---|---:|---:|---:|
| Frozen or reset per launch | 1 / 0 | 5 / 1 | 1 / 1 |
| Online | 1 / 0 | 4 / 0 | 0 / 0 |
| Wins only | 2 / 0 | 7 / 1 | 1 / 1 |
| Faults only | 2 / 0 | 8 / 0 | 1 / 0 |
| Cold | 2 / 0 | 7 / 1 | 1 / 1 |
| Nonlocal | 1 / 0 | 5 / 1 | 1 / 1 |

Only the nominal award for the chosen stroke updates memory. A and B start separately. Online changed 14 and four decisions. A gained 64 and 83 and lost 38, 70 and 76. B lost 150. Cold removes the priors but still has both acquired strokes. These are archived development panels, with replay from a common native cut and no propagation of a changed shot to the rest of a rally. Neither promotion gate passed. Stop this selector and two-template projection.

Run `python -m scripts.continual.reuse_trial 1` then `python -m scripts.continual.reuse_score`. The 404 native branches including source controls took 13.80 worker CPU seconds excluding imports. Run the tests to verify that changing every hidden label leaves online choices unchanged.
