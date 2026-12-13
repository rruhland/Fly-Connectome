# Can the arm reuse the change that repaired a failed swing?

**A matched change helped practice, but copying the corresponding winning movement recovered more failed attempts.** Selecting winners by their overall success on other training shots then failed on later arrivals. Keep the current direct player. These historical simulations test training ideas. They earn no new streak credit.

## Transfer a correction after observing a failed attempt

[TT2350](protocol.json) used 4,032 earlier TT2310 attempts on 14 low arrivals from TT2260. For each unsuccessful motor adjustment with at least one win on the same arrival, find the closest winner by Euclidean distance in the ten motor coordinates. This gave 3,260 failure-to-success pairs. These training movements came from a teacher. Only the public award is needed to pair them.

The evaluation used the same six fixed starting movements on each of 20 rapid low and 43 deep drill approaches as [TT2314](../tt2310_rapid_practice/README.md). Of 378 attempts, 352 failed. The measured input is TT2322's optical forecast and joint-derived estimate of the swing around the expected strike. It was available in 353 attempts. On the rest, requested movement supplied a fallback. Features were scaled by variation among earlier eligible failures. Each failed attempt received three proposed changes, one from each of the three closest distinct earlier arrivals.

[TT2351](../tt2351_direction_trials/protocol.json) replayed each alternative under native physics. [TT2352](../tt2352_direction_audit/summary.json) checked the original awards, touches, costs, source pairs and movement construction. The table counts failed starting attempts recovered by the first proposal, by any of three, and by the first successful proposal surviving **both** ±1 mm onset height changes. Six attempts on one arrival are correlated.

| Proposal | Rapid first | By three | Both shifts | Deep first | By three | Both shifts |
|---|---:|---:|---:|---:|---:|---:|
| Matched change | 6 | 18 | 10 | 14 | 24 | 2 |
| Copy the matched winner | 14 | 23 | 12 | 12 | 29 | 3 |
| Match on commanded motion | 6 | 13 | 8 | 10 | 20 | 2 |
| Reverse the change | 1 | 4 | 2 | 2 | 6 | 0 |
| Rotate changes between arrivals | 1 | 4 | 3 | 3 | 15 | 3 |
| Random direction of equal length | 0 | 3 | 1 | 2 | 3 | 0 |

Some copied winners repeated one of the six original options. Excluding those proposals still leaves 48 recoveries by copying versus 42 using the change. Across distinct approaches where all six original options failed, applying changes added 3/11 rapid and 12/34 deep. Copying added 3 and 9. Rotating changes also added 12 deep. Starting only from the primary TT2051 movement, matched changes rescued one rapid and three deep failures by three. None of these retries are available during a live shot.

## Choose earlier winners before swinging

[TT2353](../tt2353_shared_strokes/protocol.json) tested all 329 distinct earlier winning adjustments across the 14 training arrivals, giving no credit for success on the arrival that generated a movement. There were 230 strokes with a win elsewhere, including 135 with a win at nominal and both shifted heights on the same other arrival. The top movement won on five other arrivals, three through both shifts. Ranking counted such wins twice. For the practice set, each option already covering an arrival discounted it by a factor of five.

[TT2354](../tt2354_stroke_transfer/summary.json) reports distinct later arrivals with at least one win and how many had a movement surviving both shifts. The six-option counts allow six attempts including TT2051. Selecting the first win from the new six preserved three rapid and one deep through both shifts, the same as the old six.

| Movement | Rapid of 20 | Both shifts | Deep of 43 | Both shifts |
|---|---:|---:|---:|---:|
| TT2051 alone | 5 | 3 | 5 | 1 |
| Highest ranked alone | 3 | 2 | 0 | 0 |
| Earlier TT2312 six | 9 | 3 | 9 | 1 |
| New six | 6 | 4 | 9 | 1 |

[TT2355](../tt2355_shot_concentration/summary.json) checked how training success clustered. Just five arrivals accounted for all 186 wins surviving both shifts outside their source. Four accounted for 185. In 4,096 shuffles preserving each arrival's eligible donors, number of wins and paired successes, 1,554 yielded a stroke winning on at least five arrivals and 3,778 had a stroke surviving both shifts on at least three. There were 48 strokes winning on at least three arrivals compared with a shuffled median of 35. Only four shuffles reached 48. Many strokes share ancestry, so these counts describe concentration and cannot establish statistical significance. Repeated transfer between some arrivals and coverage of difficult arrivals need separate tests.

## Reproduction

Use the project virtual environment and the thread settings in [TT2310](../tt2310_rapid_practice/README.md). Start with the parent artifacts and clean output directories for these modules. Run each with python -m scripts.experimental followed by a dot and the listed module.

1. tt2350_transfer_directions
2. tt2351_direction_trials design, then run SLOT separately for 0, 1 and 2
3. tt2352_direction_audit
4. tt2353_shared_strokes design, then train SLOT separately for 0, 1 and 2, then save
5. tt2354_stroke_transfer 0
6. tt2355_shot_concentration

[Regression tests](../../tests/test_tt2350_transfer_directions.py) reconstruct the source pairs, choices, original outcomes, panel scores and concentration comparison from saved records.
