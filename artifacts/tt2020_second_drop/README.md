# TT2020–21 · Can the next drop use what the wrist learned?

Matching the first drop's memory to the same physics gave **no clear advantage**. It produced three ten-flight runs in four attempts versus two with a reset. But rotating memory between different simulated setups reached ten on all four. Carrying memory increased the mean first-rise error. [Protocol](protocol.json) · [Results](summary.json)

## What changed

Each of the four [TT2000](../tt2000_height_memory/README.md) runs learned a final effective response from the observed height history. Each then had a second release in the same hidden dynamics, with a new seed. The controller received only the scalar memory and public signals. It restarted all other within-drop state including tilt. The arm and surveyed wrist calibration, delay from prior table motor traces, designed bounce motor, 60 Hz sensing and 270-command cap stayed fixed.

| Starting estimate and updates | R | S | T | U | At least ten | Mean first-rise error |
|---|---:|---:|---:|---:|---:|---:|
| Previous drop, continue learning | 1 | 14 | 11 | 13 | 3/4 | 34.09 mm |
| Wrist table estimate, continue learning | 8 | 14 | 3 | 14 | 2/4 | 27.02 mm |
| Other setup's final estimate, continue learning | 13 | 14 | 14 | 13 | 4/4 | 36.34 mm |
| Previous drop, lock height response | 13 | 14 | 3 | 13 | 3/4 | 34.09 mm |

Rotation gave R the estimate from U, S from R, T from S and U from T. On 20 matched consecutive flights after the first through flight ten, continued learning gave 15.34 mm mean absolute height error vs 12.27 mm when locked. R had no such matched pair. Its second strike missed a qualifying rise, so a run with 12 total awards at cutoff scored only one consecutive flight. The successful T run with continued learning dropped after 11.

## Does the first strike require a different response?

[TT2021](../tt2021_phase_carry/summary.json) used the table estimate at release, then restored the earlier drop estimate on the first observed descent after a reversal. All commands through the initial award and all first rises matched reset. On the same releases this recovered R, but T failed earlier. Matched carry reached **13, 14, 6, 13**. Rotated carry reached **4, 14, 14, 13**. Both reached ten on three of four. This follow-up reused the observed difficulties and did not pass its criterion.

These tests support checking a distinction between the initial release and later contacts. They do not justify keeping a setup-specific scalar across drops. Four dynamics with one paired second release each are insufficient to resolve the effect of small response differences. The remaining task includes an actual switch back to table play on the same assembly. No hardware was tested.

## Reproduce

The test reconstructs the decisions from the recorded wrist observations and verifies the native award evidence. To generate from scratch with TT2000 available, run each module in order using design, run for indices 0 through 3, then report. [TT2020](../../scripts/experimental/tt2020_second_drop.py) · [TT2021](../../scripts/experimental/tt2021_phase_carry.py)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m pytest -q tests/test_tt2020_second_drop.py
```
