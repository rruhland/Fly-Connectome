# TT1753 · Which change helped on the first rise?

**The two changes worked best together.** On the [TT1750](../tt1750_changed_contact/README.md) releases, the mean reduction from changing the rebound estimate was 6.38 mm with the original allowable range and 16.86 mm with the wider one.

| One change, holding the other fixed | Mean error reduction | Strict improvements |
|---|---:|---:|
| New estimate, original range | 6.38 mm | 3/8 |
| New estimate, wider range | 16.86 mm | 8/8 |
| Wider range, original estimate | 0.39 mm | 1/8 |
| Wider range, new estimate | 10.87 mm | 6/8 |

The difference between the first two effects was 10.48 mm. A higher rebound estimate asks for less upward speed and can run into the original limit on downward speed. The four comparisons use identical releases and full closed-loop observations, so the resulting motions can differ after the first command change. The table estimates also differ in training examples and calibration procedure.

Combining both changes lowered mean error by 17.25 mm. Omitting one pair at a time gave reductions between 15.62 and 19.70 mm. This is a descriptive sensitivity check on eight paired releases across two simulated settings. It does not give a confidence interval.

[Paired effects](summary.json) · [Analysis](../../scripts/experimental/tt1753_first_rise_factors.py) · [Reproduction](../tt1750_changed_contact/README.md)
