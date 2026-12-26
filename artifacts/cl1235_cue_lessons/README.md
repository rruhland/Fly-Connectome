# CL1235 · Learning from the next camera estimate

[Protocol](PROTOCOL.md) · [Extraction and fitting](../../scripts/continual/cue_lessons.py) · [Parameters](fit.json) · [Results](results.json) · [Tests](../../tests/test_cue_play.py)

**Median fourth-contact timing error fell from 30 to 16 ms.** The compact fit had a slightly better mean. Neither fit uses contact labels for training. These are retrospective errors on fixed trajectories. [CL1236](../cl1236_cue_play/README.md) tests the effect on actual decisions.

Use the first provisional estimate of an approaching contact and the last available estimate before the camera recognizes the following flight. Their difference teaches the model what a later image will reveal about the current approach. No lesson without a recognized transition. Limit training discrepancies to 100 ms and predictions to 65 ms in either direction. Fit a ridge regression with diagonal penalty eight to 132 examples from CL1199 guided, CL1219 changing carry and the two CL1228 histories.

The compact fit uses an intercept, estimated launch and paddle speeds, apparent rebound, position in the sample interval and whether this is a later approach. This already includes encoder information in the original paddle speed estimate. The larger fit adds starting pitch, current offset and tracking error plus five measured and five issued joint changes. Each change averages the three pitch axes. All features precede the current command.

| CL1232 fresh subset | Count | Original | Compact | With motion history |
|---|---:|---:|---:|---:|
| All matched provisional forecasts | 88 | 23.02 / 25.10 | 18.80 / 21.44 | 18.02 / 22.77 |
| Third after powered second | 27 | 16.87 / 20.00 | 13.01 / 13.21 | 9.23 / 12.19 |
| Fourth after powered pair | 13 | 30.13 / 32.38 | 18.88 / 19.36 | 16.13 / 20.87 |

Entries are median / mean absolute error in ms against the simulated collision. The forecast is matched by contact number. There were 34 later touches with no matched provisional forecast, all at contact six or later. On the 13 fourth approaches, motion history saved 55, 50, −30 and 75 ms of summed absolute error by installation. Both fits retained a gain after removing their best installation. The test and training use related simulation families.

Run `python -m scripts.continual.cue_lessons`. Python CPU 2.97 s.
