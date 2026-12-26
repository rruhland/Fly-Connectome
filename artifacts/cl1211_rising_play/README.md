# CL1211 · Does using an early rise improve sustained play?

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/rising_play.cjs) · [Trial](../../scripts/continual/rising_play.py) · [Replay](../../scripts/continual/rising_play_score.py) · [Results](results.json) · [Tests](../../tests/test_lift_lead.py)

Act on [CL1210](../cl1210_early_energy/README.md) as soon as available while a provisional first rebound request is active. Change the forecast time alone or also estimate needed speed from the observed ratio of rising to incoming speed. Optical confirmation still overrides the request. On the same 32 releases as [CL1209](../cl1209_lift_lead/README.md), revisions began on 30, a median 67 ms before confirmation. No change to authorization, grip updates, motion limits or setup. Python replay checks timestamps, launch estimates, control readout and the first differing command per installation against actual available packets.

| Condition | Powered seconds | Pairs | Triples | Total hits | Hits on 8 grip changes | Open at 2 s |
|---|---:|---:|---:|---:|---:|---:|
| CL1199 guided | 21 | 7 | 3 | 35 | 5 | 2 |
| Time | 21 | 7 | 4 | 37 | 9 | 3 |
| Time and speed | 21 | 7 | 2 | 35 | 9 | 3 |
| Time and speed, joint fit frozen after setup | 20 | 6 | 2 | 31 | 6 | 2 |
| CL1199 guided, joint fit frozen after setup | 20 | 5 | 2 | 30 | 5 | 2 |

**Keep the existing player.** Time alone gained four on 119934 but lost one each on 119912 and 119920, including the previous pair on 119920. Matched rapid turns fell from 2.39 to 2.03/s and jerk per speed from 709 to 698. Revising speed as well lost two previous triples and one pair. Against its own frozen control, continued joint learning gained four but displaced a triple. There is no matched freeze of time alone. All had median one and best five, two powered seconds and six total hits on four first offers, one missed start, no held starts and no sustained preparation flags. Neither revision gained a powered second on the weakest eight drops. No hardware evaluation.

Python CPU 639.10 s including generation and replay, excluding Node.

```sh
python -m scripts.continual.native_batch rising_play 0 1 2 3
python -m scripts.continual.rising_play_score
```
