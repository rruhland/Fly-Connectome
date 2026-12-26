# CL1504 · Better evidence from a fault never changed the selected stroke

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/lesson_identity.py) · [Matched scorer](../../scripts/continual/lesson_identity_score.py) · [Results and traces](results.json) · [Tests](../../tests/test_lesson_identity.py)

**Stop this selector.** Using the incoming camera forecast to judge a fault improved the estimate of racket response. Every decision still chose the same second stroke, including with all updates disabled. It earned 54 of 118 isolated table replies and 34 at all three heights. The original movement earned 47 and 43. [CL1506](../cl1506_lesson_choice/README.md) separately checks what happens if the player retrieves the stroke associated with the most likely racket.

## Why the prior overruled every lesson

Use the first eight [CL1493](../cl1493_interactive_credit/README.md) launch groups, 34 public cues. The assisted prior includes paired award bits for two movements in each of two practice sessions. Each launch has equal weight. Add half a win and half a fault overall. These are learned probabilities for ranking movements.

| Practice session | Original | Second | Preferred margin |
|---|---:|---:|---:|
| Stock | .6556 | .6500 | Original by 1/180 |
| Weaker | .0556 | .2667 | Second by 38/180 |

If the probability of the weaker response is *p*, the expected advantage of original is (1 − 39*p*)/180. Original needs *p* at most 1/39, about 2.56%. But starting at .5 and allowing [CL027](../cl027_mount_memory/README.md)'s 10% chance of switching at each step keeps *p* between .1 and .9 at decision time. Even a perfectly informative result after the last shot could never retrieve original. **Check whether the range of prior probabilities can reach both actions before undertaking interactive trials.** This failure is in the decision rule, independent of the accuracy of the update.

## What a single result revealed

After choosing the motor, read the current six-coordinate public forecast and only the selected nominal award. For each practice session estimate that movement's award probability on the nearest shot from each of the four closest distinct launches, adding two observations at the global rate. Update session probability by Bayes' rule before applying the transition. This uses the forecast only to interpret evidence. The historical decoder still uses the current forecast and reference to generate five joint commands. See the [COIN feedback implementation](https://github.com/jamesheald/COIN/blob/796a8dad3861cbc7c5702ae2d0925f2421e9b9eb/COIN.m#L719-L765) for the distinction between prediction and assigning responsibility.

In the balanced audit force one source stroke, update from its one bit, then choose on the next different opening at unchanged response. Reset between probes. Fifteen consecutive pairs × two possible source strokes × two responses share 16 launches. Brier error is the squared error of the weaker-response probability before transition. Report both signs of the observed bit. In the expanded test substitute [CL1498](../cl1498_impact_speed/README.md)'s second movement without using any of its outcomes for fitting.

| Source motor set | Result | Probes | Conditional error | Global | Exchanged | Frozen |
|---|---|---:|---:|---:|---:|---:|
| Original and second | Win | 32 | .0962 | .1132 | .1160 | .2500 |
| | Fault | 28 | .0791 | .1246 | .1409 | .2500 |
| | All | 60 | .0882 | .1185 | .1276 | .2500 |
| Original and expanded | Win | 36 | .1246 | .1332 | .1377 | .2500 |
| | Fault | 24 | .0502 | .0985 | .1162 | .2500 |
| | All | 60 | .0948 | .1193 | .1291 | .2500 |

Global ignores the forecast. Exchanged rotates the prior award records by half the cue list while retaining global rates. Every control chose the second stroke on the next opening, giving 34/60 legal with 20 stable, or 44/60 with 22 stable using expanded. No one-lesson action gain.

## One pass through changing conditions

The remaining 16 development launches provide 59 cues per order. Each run starts from the same prior, changes racket before game 12 and restores before game 20, zero based. These are archived two-write delayed native reissues from identical public cues, without later optical revision. Historical later shots remain available even after a new loss. The player sees no material labels, alternative awards or shifted grades. No new simulator calls, complete-game streak, held hardware or novel setup test. The original motor banks and aggregate summaries had already used this development panel.

| Policy | Stock first / 59 | Weaker first / 59 | Total | All heights | Openings / 32 | Openings only from reset / 32 |
|---|---:|---:|---:|---:|---:|---:|
| Conditional, global, exchanged, frozen, either sign, reset or fixed second | 31 | 23 | 54 | 34 | 18 | 18 |
| Original | 29 | 18 | 47 | 43 | 16 | 16 |
| CL1493 confidence | 32 | 21 | 53 | 42 | 16 | 17 |
| Conditional with expanded, also fixed expanded | 26 | 29 | 55 | 29 | 23 | 23 |
| CL1493 confidence with expanded | 31 | 25 | 56 | 40 | 20 | 21 |

Conditional gained 16 and lost nine against original, +4 after dropping both copies of its best launch. Against confidence it gained six and lost five, −1 after removal. These comparisons measure a fixed motor advantage. Stock-first block sizes were 22, 23 and 14 as in the reverse order. Conditional won the first shot in each block 1/0/0 and 0/1/1 respectively, first five 2/3/4 and 0/4/2, totals 13/7/11 and 6/14/3.

Grading with the session supplied would recover 63 nominal and 48 all-height replies. The best of both movements per shot gives 63 and 49. Expanded gives 66 and 48 with session known and 66 and 49 per shot. The isolated action opportunity is real. On CL1493 common windows the mean number of turns went from .88 to 1.29 issued and 3.90 to 6.51 measured, exceeding the motion guard. Jerk per speed rose from 445 to 473 and 694 to 802 s⁻². No matched windows for original against expanded.

## Reproduce

Run from the repository root. Generate in a disposable checkout with only this directory's results.json absent. The stored archive tests run separately, and the scorer creates its output exclusively. One numerical thread. Score assembly .252 CPU seconds, .28 including serialization and shutdown. Six tests used 1.67 CPU seconds including interpreter startup. The preliminary in-memory score and inspection were unmetered. Original native costs belong to CL1493 and CL1498.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m scripts.continual.lesson_identity_score
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_lesson_identity.py
```
