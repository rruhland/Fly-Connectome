# TT2000 · Correcting the height of a bounce from one wrist camera

The player started with [wrist measurements of nine table strikes](../tt1991_wrist_rebound/README.md) and no bounce examples. On four fresh simulated drops under changed physics, the measured prior and online correction produced **4, 14, 14 and 14 consecutive flights**. The same correction starting from 0.5 produced 7, 1, 12 and 1. A fixed 0.8 from earlier experiments reached ten on all four. [Plan](protocol.json) · [Replay summary](summary.json) · [Code](../../scripts/experimental/tt2000_height_memory.py)

## What the player learned

All roles used the [TT1970](../tt1970_wrist_chain/README.md) encoder response, surveyed arm, level home, wrist orientation and existing TT1840 tilt correction. The motion model uses earlier table encoder traces from games that had other cameras. The bounce motor remains task-specific. This pilot tests reuse of a contact estimate and adaptation within a drop. It does not show autonomous invention of the skill or retention after a switch back to table tennis.

On the first observed descent after each optical reversal, the player estimates rise from the highest observed ball center and the encoder-based paddle height near the reversal. It compares the square root of rise relative to the 120 mm target to one. One quarter of this error updates the effective rebound, limited to ±0.08 per flight. Excess height raises the estimate and reduces the next requested pulse. This adjustment can compensate for timing or actuation error too. It is not a measurement of a material constant.

## Consecutive verified flights

| Hidden profile | Gravity scale | Wrist estimate + update | Wrist fixed | Fixed 0.8 | 0.5 + update | Matched pairs after first | Mean absolute error, updated / wrist fixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| R | 0.89 | 4 | 2 | 13 | 7 | 1 | 57.8 / 65.3 mm |
| S | 1.12 | 14 | 15 | 13 | 1 | 9 | 10.9 / 19.9 mm |
| T | 1.00 | 14 | 15 | 14 | 12 | 9 | 20.7 / 29.0 mm |
| U | 1.00 | 14 | 14 | 13 | 1 | 9 | 18.9 / 23.1 mm |

Each release changed contact, drive and wind together. Gravity shifts are synthetic stress tests. Scoring stops at the first missing flight index. The R updated tape earned ten awards in total and eventually dropped. Only four were consecutive. R with fixed wrist response stayed in play to the 4.5-second cap but lost continuity after two. Counts among capped runs also depend on bounce height.

Starting at the wrist estimate of 0.929 reduced mean first-rise error to 24.82 mm from 199.45 mm with the cold response. Both wrist roles had identical first rises. The fixed 0.8 control averaged 21.67 mm. The new update reduced mean error from 25.46 to 18.30 mm over 28 matched later flights through flight ten. Three releases contribute nine pairs each and R only one. These repeated flights share four trajectories. The predefined precision criterion passed. Ten-flight success tied the fixed wrist estimate at three of four. There is no survival advantage over fixed 0.8.

The audit reconstructed 3,746 wrist commands from public sightings and encoders, checked native event indices and motor digests, and recorded minimum clearance above 2.49 mm. All runs used the simulated longer-neck assembly. Physical hardware and unknown camera calibration remain untested.

## Reproduce

Run the test against the recorded trials. To generate from scratch with the source checkpoints present, use the design command once in a clean output location, run indices 0 through 3 and then report.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m pytest -q tests/test_tt2000_height_memory.py
# For fresh generation in a checkout without the TT2000 outputs
.venv/bin/python -m scripts.experimental.tt2000_height_memory design
for i in 0 1 2 3
do
    .venv/bin/python -m scripts.experimental.tt2000_height_memory run "$i"
done
.venv/bin/python -m scripts.experimental.tt2000_height_memory report
```
