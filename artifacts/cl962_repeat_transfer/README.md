# CL962 · Learning the rhythm of successful play reduced jerk but increased reversals

[Protocol](PROTOCOL.md) · [Training](../../scripts/continual/repeat_transfer.py) · [Control](../../scripts/continual/repeat_transfer.cjs) · [Replay](../../scripts/continual/repeat_transfer_score.py) · [Results](results.json)

**Keep CL960.** The transferred movement prior gained two runs through fourth and displaced one. It lost one pair, lost one active hit overall and gave up the original eight-hit run. Measured jerk per speed fell 14%, but reversals rose 10.4% and median excursion after stopping nearly doubled. Median longest run remained two throughout.

| Timing and joint information | Active at second / through third / through fourth | Active / near target | Edge / settled | Reversals/s | Jerk/speed | Median stop excursion ° |
|---|---:|---:|---:|---:|---:|---:|
| CL960 | 14 / 11 / 4 | 35 / 0 | 8 / 8 | 16.86 | 723 | .087 |
| Adjust rate and retain joint correlations | 14 / 10 / 5 | 34 / 0 | 8 / 8 | 18.61 | 624 | .172 |
| Keep original rate | 14 / 10 / 4 | 31 / 0 | 8 / 8 | 17.31 | 659 | .121 |
| Adjust rate, shared timing only | 14 / 9 / 6 | 32 / 4 | 7 / 9 | 16.09 | 670 | .096 |

Use [CL956](../cl956_shaft_learning/README.md)'s simulated drops 86402, 86406 and 86410. Selection uses eight distinct optical confirmations, which can include passive contacts. Learn normalized lag correlations from 699 applied pitch joint increments and the median time between first optical confirmations, 11 motor intervals. Adapt the correlation clock to the estimated period of each new flight. Read out a single increment conditioned on the preceding movement and the current request, using the [CL886](../cl886_motion_prior/README.md) inverse. This uses earlier bounce experience. The correlation memory stays fixed, steering and body response update during each drop.

Use the same 16 simulated releases and four held trials per role as [CL960](../cl960_rebound_cross/README.md). No premature starts or held movement. Two missed releases each. Compare public histories to first changed action, replay motion and camera timing, reconstruct training and check 1,404 conditioned actions independently. Near-target strikes in the timing-only comparison came at the expense of early successes. No evidence of useful transfer or physical safety.

Run `python -m scripts.continual.repeat_transfer prepare`, `python -m scripts.continual.native_batch repeat_transfer 0 1 2 3` and `python -m scripts.continual.repeat_transfer_score` with CL957 dependencies. 290.94 Python CPU seconds in generation and audit excluding child Node and initial prior extraction.
