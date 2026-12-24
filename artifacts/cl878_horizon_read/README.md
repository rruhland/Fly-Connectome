# CL878 · Longer predictions drove most of the excess turns

[Protocol](PROTOCOL.md) · [Readout](../../scripts/continual/horizon_read.py) · [Checks](../../scripts/continual/horizon_read_score.py) · [Results](results.json) · [Tests](../../tests/test_horizon_read.py)

**The direction finding passed. Neither player passed.** In CL876 learning the applied reference at a limit gained returns on some starts but increased opening reversals from 14 to 73. In [CL877](../cl877_turn_source/README.md) the largest local change came from replacing three and four tick predictions. Acting on the revised predictions in the simulator confirmed that distinction.

Both learners keep all CL876 applied updates. Read the updated coefficients only at one and two ticks for Short or only at three and above for Long. At the remaining horizons each uses the same initial table coefficients. The horizon is the time until the next intermediate movement target. The direct player usually gets another intermediate target every four ticks. Neither variant changes the controller rate. Once actions differ, subsequent observations, continued updates and opponents can all differ.

| Updates used | Legal returns | Total | Median | Zeros | Reference turns | Measured turns | Whole turns / moving s |
|---|---|---:|---:|---:|---:|---:|---:|
| Short | 2 5 8 1 0 2 2 2 | 22 | 2 | 1 | 54 | 27 | 25.96 |
| Long | 2 3 6 2 0 0 2 4 | 19 | 2 | 2 | 94 | 71 | 32.13 |
| All applied | 2 11 2 2 0 2 6 2 | 27 | 2 | 1 | 84 | 73 | 29.86 |
| Original | 8 3 2 1 0 0 4 1 | 19 | 1.5 | 2 | 18 | 14 | 24.55 |
| Frozen | 10 3 2 2 0 0 1 2 | 20 | 2 | 2 | 20 | 15 | 26.25 |

Turns cover the measured or commanded first 500 ms except in the final column. Short eliminated 46 of the 59 excess measured turns versus original. Shoulder and elbow accounted for all 46. The remaining 27 turns exceed the limit of 16. Short also failed to gain four returns over original or frozen and lost six returns on the first start vs original. Long tied original in total and increased opening jerk per speed from 791 to 1045 s⁻². Stop this intervention. The contrast concerns a particular shared inverse trained on clamped reference increments. It says little about how far in advance the arm should anticipate a shot.

All 16 new games passed public reissue, memory counts and independent native replay through arm failure. Opponent returned 41/41 legal shots. Reused CL875–876 development conditions, forecasting, direction, recovery and stroke assistance. Recorded CPU 194.91 s. Short policy p99 0.86 ms, full loop 35.21 ms under parallel load. Neither the table milestone nor physical jitter was tested.

In a disposable copy with CL876 dependencies run

```sh
python -m scripts.continual.native_batch horizon_read 0 1
python -m scripts.continual.native_batch horizon_read 4 5
python -m scripts.continual.horizon_read_score
python -m pytest -q tests/test_turn_source.py tests/test_horizon_read.py
```
