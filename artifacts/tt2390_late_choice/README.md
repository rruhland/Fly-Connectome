# How long can the arm keep a second movement available?

[TT2390](protocol.json) measured whether the motor could still change a low return after seeing a rebound. Use the same 20 historical TT2280 and TT2290 low approaches as TT2310. On each, start with the existing TT2051 joint commands. At the intervention, try tracking each of the 329 alternative reference paths from the earlier TT2353 practice set. Repay the accumulated difference from each desired reference at the allowed command rate, carrying any excess forward. The baseline remains an option throughout.

The timing reference is the original public velocity estimate. The first upward sample ranged from tick 0 to 15 after commitment. Two additional commands correspond to another camera period. These are native snapshot tests with timing fixed from the original record. The alternate movements may produce different images. This diagnostic uses hindsight to count availability. It gives no deployable decision rule or live scores.

| Intervention | Any legal /20 | Original losses rescued | Same rescues as onset | Paired /20 | Paired on original losses |
|---|---:|---:|---:|---:|---:|
| TT2051 alone | 5 | 0 | 0 | 3 | 0 |
| At commitment | 17 | 12 | 12 | 7 | 3 |
| First upward sample | 14 | 9 | 9 | 6 | 2 |
| Two commands later | 13 | 8 | 7 | 5 | 1 |

[TT2391](../tt2391_late_audit/summary.json) checked all 20 unchanged decisions and six alternative movements against TT2354 at commitment. Paired counts require one movement to return the nominal shot and both ±1 mm height changes at onset. The upward sample retained 75% of the nominal rescues but added only three paired arrivals over the baseline paired set, below the four required. Two were actual baseline losses, 12654 leg 1 and 3818 leg 3. The third, 11911 leg 2, was already a nominal win. The later trigger sometimes creates a new movement, so its count is not a subset of earlier coverage. It added a nominal win on 5981 leg 2 and a paired option on 5230 leg 2. It lost five of the earlier nominal rescues.

All three nominal rescues lost at the upward sample had first positive velocity at tick 11 or later. Early preparation and the ability to finish a swing after late bounces deserve separate measurement. Stop late selection among this bank of whole swings. The result does not rule out continuous feedback during preparation.

## Reproduction

Use the project environment with PYTHONPATH=.:src, MUJOCO_GL=egl and one thread each for BLAS, OpenMP and LP. In a clean output tree, run python -m scripts.experimental.tt2390_late_choice design, then the same module with run SLOT for slots 0 through 2 in separate processes. Finish with python -m scripts.experimental.tt2391_late_audit. [Tests](../../tests/test_tt2390_late_choice.py) check command limits, the prefix and the recovery sets.
