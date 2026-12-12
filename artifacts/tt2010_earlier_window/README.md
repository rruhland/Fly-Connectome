# TT2010–15 · Timing, learning from missed strokes and rapid switches

The online choice rule with 13 new strokes earned **57/87** on later archived approaches. The previous library earned 56 and ordinary play 51. On consecutive changes in several shot dimensions the scores were 6/11, 5/11 and 3/11. These are isolated decisions on fixed histories. A live game changes after a different stroke. The new library missed its promotion criterion.

## Test the same targets at different times

[TT2010](protocol.json) restored 220 approaches. On 203 a public incoming packet met the early trigger before ordinary onset. All 203 ordinary tapes reproduced contact and award, with separation error under 1e−7. The other 17 retain ordinary control. The table shows the 80 triggered cases among the 87 later approaches. The 34 ordinary faults are the denominator for available saves.

| Camera reading for the 13 whole strokes | Start | Available saves | Online legal | Frozen selector legal |
|---|---|---:|---:|---:|
| Early | Immediately | 8 | 45 | 45 |
| Early | Ordinary onset, skipping elapsed target times | 16 | 46 | 49 |
| Ordinary onset | Ordinary onset | 16 | 51 | 51 |

The same early target schedule worked better if the previous motor kept preparing until ordinary onset. Early control lost coverage of eight cases and added none compared with ordinary onset vision. Delayed and onset each covered four misses the other did not. The delayed variant recovered 15421 with stroke 12. The result rules out advancing this particular schedule as a general fix. The test does not establish a physical limit on earlier movement. [Decision details](../tt2011_timing_credit/summary.json)

## Are measured failures useful for learning?

[TT2012](../tt2012_failed_practice/protocol.json) used the 37 of 133 practice shots on which ordinary and all 13 known movements had failed. The teacher ranked previous failures on the same arrival using proximity to the blade, estimated landing error and departure speed. It perturbed the best four, then updated a Gaussian from the best four actions per batch. Controls shuffled the earlier action ranking or started from an untrained distribution. Each method used the same random innovations. The two seeded arms also used the 13 earlier trials per arrival. Nothing from that scoring interface enters the deployed camera-to-joint rule.

| Teacher seed | By 16 | By 32 | By 48 | By 64 | Legal under at least 12 of 16 new perturbations |
|---|---:|---:|---:|---:|---:|
| Ranked failures | 4 | 7 | 8 | 10 | 6 |
| Permuted ranking | 2 | 4 | 5 | 7 | 5 |
| Cold | 1 | 6 | 6 | 8 | 3 |

The required first-batch gain was three over each control. The gain over permuted ranking was two. Across all methods, 13 distinct arrivals had a solution. [TT2013](../tt2013_cross_practice/summary.json) kept the most stable solution per arrival and scored each against all earlier practice and later shots. Nine new movements returned at least one later ball. Four later misses had no solution in the original bank but now did. The two that the online selector actually saved over the old selector were 9391 and 12757. The latter already had another available winning movement. A lost win on 14193 reduced the net improvement to one. Frozen selection with the enlarged library earned 56, cold 40, shuffled 45, wins-only 58 and losses-only 57. No evidence here of an advantage from combining both kinds of feedback.

[TT2014](../tt2014_native_reuse/summary.json) reissued commands from the beginning of each physical point through the legal award for all four newly covered shots, 12757 and the four distinct delayed alternatives. Nine replays on six distinct arrivals matched the preceding events and agreed in separation velocity within 8e−13. Development only.

## Which changes remain difficult?

[TT2015](../tt2015_switch_coverage/summary.json) measured received bounces in the TT1703, TT1745 and TT1952 ordinary paths. A change means at least 24 cm lateral, 25 cm depth, 0.90 m/s forward speed, 15° direction or 1 m/s rise speed. Repeated means at least two such changes on each of two successive transitions. Groups overlap. The last column allows hindsight selection among all 26 onset programs, ordinary play and both other timings of the original 13.

| Actual arrivals or optical cue | Count | Ordinary | Old online | Expanded online | Hindsight |
|---|---:|---:|---:|---:|---:|
| All | 87 | 51 | 56 | 57 | 72 |
| Multiple changes | 48 | 22 | 26 | 26 | 37 |
| Repeated multiple changes | 11 | 3 | 5 | 6 | 10 |
| Lateral change | 42 | 19 | 23 | 25 | 34 |
| Depth change | 38 | 14 | 18 | 18 | 29 |
| Pace change | 35 | 17 | 18 | 18 | 26 |
| Angle change | 26 | 16 | 18 | 19 | 23 |
| Rise change | 8 | 4 | 6 | 6 | 6 |
| No threshold crossed | 6 | 6 | 6 | 6 | 6 |
| Projected height below 1 m | 16 | 4 | 4 | 4 | 7 |
| Actual depth at least 1.10 m | 7 | 1 | 2 | 2 | 2 |

One of 87 deliveries used a later fallback index. Eleven of the 15 uncovered arrivals were projected low or bounced deep. In contrast, ten of eleven repeated changes had a legal option. This suggests different experiments for missing physical strokes and for recognition of usable ones.

## Reproduce

Run the retained tests with the settings below. From a clean output directory the scripts under scripts/experimental run in numerical order. TT2010, TT2012 and TT2013 each take design followed by run for indices 0 through 3. TT2012 and TT2013 then take report. TT2014 takes each index without run, followed by report. TT2011 and TT2015 run without arguments.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m pytest -q tests/test_tt2010_earlier_window.py
```
