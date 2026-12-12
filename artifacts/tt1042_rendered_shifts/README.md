# TT1042 · Are translated camera estimates plausible?

At the fixed +6 command, **87/96** projections from translated optical positions were within 0.4 control intervals and 20 mm in both horizontal width and height of the estimates from newly rendered stereo pairs. The preassigned criterion was 90%, so 87 is the smallest passing count. Earlier views were less reliable.

| Clock | Within all tolerances | Median absolute time, width and height error | 90th percentile |
|---|---:|---|---|
| Cue | 74/96 | 0.148 controls, 2.6 mm, 1.7 mm | 0.547 controls, 6.5 mm, 5.4 mm |
| +3 | 71/96 | 0.174 controls, 2.4 mm, 3.0 mm | 0.504 controls, 7.8 mm, 47.4 mm |
| +6 | 87/96 | 0.137 controls, 2.6 mm, 2.8 mm | 0.373 controls, 7.7 mm, 11.8 mm |

For each of the twelve shortest qualifying TT957 prefixes, the usual stereo tracker reproduced every archived cue and encoder through +6. Starting two controls after the partner strike, eight separate copies read newly rendered ball positions translated by 15 or 45 mm in x and y. The original body and timing were held unchanged. The comparison used 1,065 original and 1,400 altered stereo exposures and 36.8 CPU seconds. The shifted rendering is a test of sensing only. It does not establish that the partner supplies these shifts or the arm would choose the same preparation.

For approximate +6 training, translate the first two position components of the original public optical history and preserve velocity, with the errors above in mind. At cue and +3 the worst projected height errors were 699 mm and 311 mm. Avoid relying on this shortcut for early bounce classification.

[Protocol](protocol.json) · [Summary](summary.json) · [Public measurements](observations.npz) · [Source](../../scripts/experimental/tt1042_rendered_shifts.py)
