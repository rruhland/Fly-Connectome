# CL678 · The relative weight of live play explains part of the interference

[Protocol](PROTOCOL.md) · [Source replay](../../scripts/continual/practice_weight.py) · [Verification](../../scripts/continual/practice_weight_score.py) · [Results](results.json) · [Tests](../../tests/test_practice_weight.py)

[CL677](../cl677_game_transfer/README.md) found that after eight table games the learner lost 11 flights relative to initial practice. The practiced inverse is a ridge regression over 560 observed movements. CL640 divides its entire sufficient statistic by 560. This preserves the initial coefficients but makes each new table movement comparable in weight to the entire practice set. Replay all 28 actual movements from CL641 and separate their contributions by the public outcome. Change only the weight of these table increments before a new drop. All arms continue learning during each drop at the same scale. No change to table behavior in this transfer comparison.

| Inverse evidence | Left | Right | Flights |
|---|---|---|---:|
| Practice alone | 5 7 12 2 | 2 11 8 10 | 57 |
| Original after eight games | 3 5 7 6 | 4 4 9 8 | 46 |
| Same weight for each of the 588 movements | 5 5 11 2 | 11 6 9 10 | 59 |
| Mean live plus mean practice | 6 5 11 6 | 4 6 9 9 | 56 |
| Mean of 20 successes plus mean practice | 6 8 10 6 | 10 10 13 6 | 69 |
| Mean of eight faults plus mean practice | 4 4 6 6 | 2 5 6 5 | 38 |

Recounting recovered 13 flights against the original, +2 and +11 on the two cameras, +6 and +7 on the schedules and +4 excluding the best paired release. It changed a command in every drop, by cycle 88 at the latest, but did not establish beneficial transfer over practice. Source averaging recovered 10 yet finished one short of the practice total. Both overweighting and the content of the extra movements matter.

The 31-flight difference between successful and failed evidence survived both camera and schedule contrasts. The groups differ in size, arm state, movement duration and game position. The reward alone does not explain the difference. See the [new source test](../cl680_outcome_reuse/README.md), [active play](../cl682_outcome_motor/README.md) and [new drops](../cl683_held_transfer/README.md). Four distinct releases observed twice. All outcomes are in simulation.

With the local CL603 simulation profile run `python -m scripts.continual.native_batch practice_weight 0 1 2 3` then `python -m scripts.continual.practice_weight_score`. Original table commands, native reintegration and new public histories checked. Recorded CPU 396.13 s.
