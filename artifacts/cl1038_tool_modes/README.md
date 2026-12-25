# CL1038 · One flight identified the motion of a flexible blade

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/tool_modes.py) · [Results](results.json)

**Fitting a decaying oscillation from the first release predicted later flexible blade speed corrections within 17.9 and 11.5 mm/s on two panels.** The previous eight-tap correction missed by 27.6 and 27.9 mm/s. This is retrospective identification at known evaluation times. It cannot tell the controller when the next strike will happen.

From the quantized encoder trajectory estimate changes of vertical hand velocity. Each change excites a relative motion that decays with time. Compare a small family of frequencies and decay rates, fitting a continuous coupling and a nuisance scale to the first drop's delivered side image displacement. Use the available camera age estimate and no hardware label. Carry only this response, without fitting to subsequent exposures. Compare with [CL1028](../cl1028_play_clock/README.md), the table mean and zero correction.

| Panel and response | Releases scored | Decaying mode | Eight taps | Table mean | Rigid |
|---|---:|---:|---:|---:|---:|
| CL1012 all | 42 | 11.55 | 16.74 | 29.17 | 27.91 |
| Flexible | 20 | 17.92 | 27.60 | 40.75 | 58.62 |
| Rigid | 22 | 5.75 | 6.86 | 18.64 | 0.00 |
| CL1029 all | 43 | 7.97 | 17.23 | 30.35 | 30.82 |
| Flexible | 21 | 11.45 | 27.94 | 43.85 | 63.10 |
| Rigid | 22 | 4.64 | 7.00 | 17.46 | 0.00 |

Mean absolute error in mm/s. Average within release over contacts two and three with available encoders through the next sample. All 44 later releases per panel are archived. Two and one respectively had no such encounter. Seven and eight quiet offers contributed near-zero error. Among the 35 scored active releases in each panel, errors were 13.85 and 9.78 mm/s vs 20.08 and 21.16 with eight taps.

All four fitted flexible responses selected 20 rad/s with decay 5/s and coupling .57–.92. The four rigid fits still found some apparent bending. Simulated blade dynamics belong to the family being fitted, so success here is limited to a matched model class. No physical identification claim. The evaluator uses [CL1037](../cl1037_flex_effect/README.md)'s original collision instants and same-position velocity differences. [CL1039](../cl1039_mode_play/README.md) tests the resulting model inside the direct joint learner.

Run `python -m scripts.continual.tool_modes`. 1.26 Python CPU seconds.
