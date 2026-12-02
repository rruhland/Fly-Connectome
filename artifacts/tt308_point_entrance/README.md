# TT308 · Separate learning earlier in the course from learning within the current rally

**Current-rally memory writes added one return across all twelve points and rescued no physically identical ball.** Retaining movements from earlier points cut total returns by 16, dominated by one 31→9 rally. Without that rally, earlier carry added six returns. The median stayed at 1.5 in all three conditions.

TT307 played twelve prespecified rotated measured launches against the ordinary TT273 physical opponent. Its live actor retained movements paid in earlier points and wrote new movements as soon as they paid during the current point. Comparing that actor to one frozen at the start of the twelve-point course changes both of those things. TT308 adds the missing control. It plays each assigned point once with the *exact factual TT307 entrance bank for that point*, held fixed during that point.

The roster remained all twelve source cards, their unmodified measured launches, start pose and independent opponent draws. All twelve entrance files and hashes were constructed before starting any new comparison. The already played first TT307 frozen point is identical in treatment, so it is reused. The remaining eleven use the original joint controller, cameras, native referee, unlimited ordinary natural play or the existing 240-alternating-return ceiling. Scores, misses, zero returns and actual opponent delivery faults all count. [Prospective sealed roster](protocol.json)

## Provenance and causal checks

The recorded 170 factual insertions leave 598 rows that match byte-for-byte between the initial and final 768-slot banks. The insertion timestamps, shot tags and exact recorded per-point counts reconstruct every before and after digest from serial 613 through 625. The reconstruction reaches the exact original final array. Intermediate stable live point backups were saved but are not needed for this recovery. An entrance contains only rows already present when that point originally began. It is never rebuilt from the scored result of the current point. [Twelve frozen entrance and lineage receipts](entrances.json)

The primary comparison is entrance-frozen versus actual live on each point. A changed issued command must follow a real prior own legal landing. The physical events and all commands before the first differing command must match. If a first action change comes between offers, its next physically acquired ball is reported separately, rather than retrospectively counting a previously paid shot as being under the changed action. Exact incoming equality includes the real far hit, far separation and actual legal near bounce. Later reactive changes are valid effects on rally length but are not automatically rescues on an unchanged incoming ball.

The second comparison holds both groups frozen. It compares the original TT307 starting bank with each individually attained entrance bank. Both comparisons are the same twelve assignments. Their pointwise score differences add to the original frozen-to-live difference, but this is a decomposition along the *actual chronological course*, not two independent causal population effects. For example, movements earned because of a within-point correction in an earlier rally are legitimately part of the retained effect on a later rally. This diagnostic does not replace TT307's separate eight-start frozen held test.

## All twelve native points

| Condition | Own / far returns | Median own | Zeros | ≥5 | ≥15 | ≥30 | ≥100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original frozen bank | 51 / 61 | 1.5 | 5 | 3 | 1 | 1 | 0 |
| Frozen at its own factual point entrance | 35 / 45 | 1.5 | 5 | 4 | 0 | 0 | 0 |
| Actual uninterrupted live | 36 / 46 | 1.5 | 5 | 4 | 0 | 0 | 0 |

The carry deltas in assignment order were `[0, 0, +6, 0, 0, −22, 0, −2, 0, 0, +2, 0]`. The per-start mean was −1.33 with a descriptive paired bootstrap interval of −5.50 to +1.33. Removing the largest absolute change (9831, 31→9) leaves +6 across eleven points, mean +.55 with an interval of −.36 to +1.82. This sensitivity illustrates that the original long rally controls the aggregate sign, not that it should be dropped. The current-point mean is +.083 with an interval of 0 to +.25 and loses all of its gain if the sole affected score is omitted. All three columns contain four requests without an eligible far feed and zero far delivery faults on eligible feeds. [Full score, sensitivity and opponent denominators](results.json)

Current-point learning actually changed issued commands in four points. They agree through the first changed control at 514, 306, 923 and 383, after respectively 5, 2, 8 and 3 physically paid own returns and **19, 9, 45 and 16 actual stored rows**. All four first affected incoming balls were identical. In the entire within-point comparison, 43 actual incoming balls matched exactly. Both policies returned 35 and missed eight, with zero payment flips. The carry comparison likewise had no payment flips on 23 exact shared arrivals, of which 17 were returned by both and six missed by both. [All native prefixes, credit tags and shared receipts](results.json)

On 7751, the first changed action after real credit was at 8.567 s on the sixth exact incoming ball. Both versions returned it. The live departure was `[−.295, +3.311, +3.414] m/s`, versus `[−.601, +3.535, +3.939] m/s` frozen. The next actual opponent ball bounced 7.7 cm farther right and 26.3 cm deeper in the live branch. The resulting point reached seven own returns instead of six. That is one real within-point benefit through a changed reactive reply. It is not an improvement in conversion of an identical late ball. The other three command changes had no effect on total score. [Matched shot and exact new departure](results.json)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt308_point_entrance prepare
python -m scripts.experimental.tt308_point_entrance run
python -m scripts.experimental.tt308_point_entrance report
pytest -q tests/test_tt308_point_entrance.py
```
