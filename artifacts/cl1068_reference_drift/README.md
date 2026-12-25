# CL1068 · Many recoveries stopped in the wrong place

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/reference_drift.py) · [Results](results.json) · [Tests](../../tests/test_return_window.py)

Inspect all 179 [CL1067](../cl1067_return_window/README.md) recoveries at the next cue. Count a displacement when the maximum joint error relative to the first issued position is over one degree. Stable means the maximum excursion on any axis over the preceding 12 intervals through the cue was under .1 degree. In all 30 stable cases the prior tick's applied reference was displaced over one degree, joint tracking error was under .1 degree and the decoder's pitch reference estimate was within .1 degree of home.

| History | Displaced | Stable and displaced | Shoulder / wrist pitch | No material writes in previous 12 | Warnings / false alarms |
|---|---:|---:|---:|---:|---:|
| CL1065 sample only | 15 | 12 | 2 / 10 | 10 | 13 / 0 |
| CL1066 current | 13 | 10 | 9 / 1 | 9 | 11 / 0 |
| CL1066 recent | 13 | 8 | 5 / 3 | 8 | 8 / 0 |

The retrospective audit can see the applied reference. The warning uses 12 quantized pitch samples, the public starting command and the learner's own estimate. Check every prefix of recovery, recording the first stable encoder offset over one degree with estimated pitch home error below .1 degree. It flagged 32 of 41 displacements with median lead 32.5 cycles and missed nine. A warning may precede later movement. The warning and stable categories need not coincide. The two CL1066 histories share launches. These thresholds were selected for diagnosis on this development data. A quiet encoder does not establish a quiet blade or physical safety.

The gain observer integrates predicted increments, so a small sustained error can leave its predicted reference at home while the applied one has drifted. [CL1069](../cl1069_encoder_anchor/README.md) tests an observer correction during actual play. No active gain follows from the diagnostic alone.

Run `python -m scripts.continual.reference_drift`. Recorded Python CPU .72 seconds.
