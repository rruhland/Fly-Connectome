# CL425 · Matching the movement to the camera delay is worth 77 legal returns

[Protocol](PROTOCOL.md) · [Phase correction](../../scripts/continual/image_delay.py) · [Trials](../../scripts/continual/image_delay_trials.py) · [Score](../../scripts/continual/image_delay_score.py) · [Results](results.json) · [Tests](../../tests/test_image_delay.py)

Apply a delay after the public tracker. Starting at CL420's original optical cue, issue zero commands until the first packet is available. Recover the same five joint rates from CL404's 70 demonstrations. Advance along the integrated path at a higher initial speed, catching up at 60% of the original predicted arrival interval with a continuous slope. Keep the original clipping and 4096-step command grid. The intervention delays only movement onset in these matched trials. The physical cuts assume the original task state at that cue. Later recovery, the trigger and camera timing in complete play are tested separately in CL426–427.

Each cell reports nominal legal / also legal under both ±1 mm changes among the same 136 arrivals. Rows are actual delay and columns are the assumed delay. All delays in control periods at 60 Hz.

| Actual | Assume 0 | Assume 3 | Assume 6 |
|---|---:|---:|---:|
| 0 | 96 / 82 | 33 / 18 | 5 / 2 |
| 3 | 60 / 42 | 93 / 76 | 16 / 3 |
| 6 | 6 / 2 | 63 / 42 | 77 / 56 |

**Timing matters.** The paired diagonal earned 266 legal, 214 stable vs 189 and 136 at the best single setting. Legal gains over the best constant were 45 and 32 on the two launch panels. Contact totals differed by just four compared with the best contact constant. Matching the full 100 ms lag still lost 19 legal returns compared with no lag, so the task remains harder even with supplied timing. The 408 opportunities reuse 136 inputs three times. These are sensitivity results. No timing was inferred in this test.

Verified every command and delay prefix and the original CL420 outcomes. With CL161 settings run `python -m scripts.continual.native_batch image_delay_trials 0 1 2 3`, then module `scripts.continual.image_delay_score`. 2,122 native branches used 77.26 worker CPU seconds in 35.25 seconds elapsed.
