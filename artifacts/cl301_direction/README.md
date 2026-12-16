# CL301 · Steering the first impact with a table-trained orientation estimate

[Protocol](PROTOCOL.md) · [Per-tick policy](../../scripts/continual/impulse_direction.py) · [Native trials](../../scripts/continual/impulse_direction_trials.py) · [Reissue and scoring](../../scripts/continual/impulse_direction_score.py) · [Results](results.json)

**The same starting release could be steered both ways on 8/8 pairs after table practice.** Without the orientation estimate, 0/8 could. Every control, even doing nothing, earned the first flight on all sixteen attempts. The centered release makes a first award an inadequate test. Here the requested direction was 3.15° either side of vertical. Errors refer to the change in ball velocity measured in the x-z plane.

| Calibration before release | Both signs | Mean error | Profile A | Profile B |
|---|---:|---:|---:|---:|
| All readable table outcomes | 8 | 0.25° | 0.26° | 0.25° |
| First readable | 8 | 0.57° | 0.57° | 0.57° |
| Legal only | 8 | 0.23° | 0.23° | 0.23° |
| Fault only | 8 | 0.36° | 0.37° | 0.35° |
| No experience of current attachment | 0 | 6.71° | 6.70° | 6.72° |
| Sign only, fixed magnitude | 8 | 1.12° | 1.13° | 1.12° |
| Reversed | 0 | 13.21° | 13.18° | 13.23° |
| No motion | 0 | 6.71° | 6.70° | 6.72° |

Both legal and fault observations alone were useful. Removing the legal observations hurt precision on both profiles. Removing faults slightly improved precision. Only 20 of the 26 attempts had readable velocities. The four histories come from [CL087](../cl087_live_impulse/README.md), processed by [CL166](../cl166_impact_readout/README.md). Practice updates the estimated orientation from each observed change in ball velocity and the inferred blade orientation. Averaging double angles removes ambiguity between the two sides of the paddle. The independent release seeds cover two combined physics changes for each physical attachment. Only four independent practice histories underlie the eight releases.

A fixed feedback law compares the requested impulse direction with the current estimated face normal. It converts the difference to five joint rates using the tangent of the TT1065 body model learned from table optics. This is designed feedback with learned geometry and calibration. No oscillator, target trajectory, reference stroke or prescribed contact time. The evaluator supplies the objective, starting posture, centered release and matching table history. No drop experience, in-drop learning or live ball tracking. Repeated bouncing, vision-based goal selection, table returns and hardware remain open.

All 3,584 commands were reissued from body readings and the supplied objective. Each record passed a second native replay with simultaneous collision audit and matching separation velocity. Cost was 70.93 worker CPU seconds. From a scratch checkout in the CL161 environment run `python -m scripts.continual.impulse_direction_trials SLOT` for slots 0 through 3, then `python -m scripts.continual.impulse_direction_score`.
