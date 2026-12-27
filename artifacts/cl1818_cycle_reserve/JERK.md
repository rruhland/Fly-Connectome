# When the phase bound adds jerk

[Read-only diagnostic](../../scripts/continual/cycle_reserve_jerk.py) · [Per-drop results](jerk.json) · [Experiment](README.md)

**Target the movement shared by shoulder, elbow and wrist after the first cycle.** It accounts for 79% of the measured excess and 92% of the commanded excess. The largest individual contributor, shoulder, accounts for only 35% of the measured excess.

Compare the phase-only follow-up against ordinary on the same 13 switched drops. The other three never switched and had identical commands. Use the last sample before onset through the earliest stop across all eight roles. At 30 Hz, sum squared third differences of joint positions in degrees. This equals summed squared jerk divided by 30⁶. It is an additive quantity in degree². The main report's duration-weighted jerk per speed also normalizes by movement and speed, so the percentages here describe energy only.

| Phase minus ordinary | Shoulder | Elbow | Wrist | Roll | All axes | Of which shared pitch |
|---|---:|---:|---:|---:|---:|---:|
| Issued | 16.81 | 15.37 | 15.76 | 5.91 | 53.85 | 49.69 |
| Measured | 6.70 | 4.65 | 5.81 | 1.74 | 18.90 | 14.99 |

Pan contributed zero. Shared pitch is the squared projection onto the unit vector with three equal pitch components. It is already part of the all-axis total. Assigning each third difference to its final read, measured excess was +0.21 through read 7, +4.87 on reads 8–15 and +13.82 from read 16 onward (73%). Read zero is the switch. Earlier common prefixes cancel. The total rose from 53.86 to 72.76. The late window includes only sufficiently long activations, so this locates accumulated excess rather than a typical per-read increase.

**Proposed test.** Keep the phase clock and relative pitch rates. Use the last two issued rates to estimate common pitch acceleration and learn one bounded correction that penalizes changes in this acceleration. Increase its weight smoothly over the first estimated period. Keep ordinary braking and caps. Compare against smoothing all three rates independently at matched movement speed and against no correction. Require lower whole-arm measured jerk per speed while retaining the 31 powers and timing floor of 25 on these development cases. Then require improvement on new camera starts. No motor or grade was changed by this analysis.

To regenerate with the existing Python environment, run `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.continual.cycle_reserve_jerk` from the repository root in a separate copy with only this study's `jerk.json` absent. The command creates that file exclusively.
