# CL1122 · The arm settled sooner on all three flexible setups, with higher startup jerk

[Protocol](PROTOCOL.md) · [Calibration](../../scripts/continual/centered_setup.py) · [Checks](../../scripts/continual/centered_setup_score.py) · [Results](results.json) · [Tests](../../tests/test_encoder_tail.py)

The second empty calibration pose had pitch offsets of −30, +13 and +22 encoder counts. Their sum was only five. Redistribute that sum to +2, +2 and +1 while keeping pan, roll, duration and the first pose unchanged. The summed pitch matches at the endpoint. The camera's position and measured angles can change. The existing controller still estimates the camera delays and paddle mounting, then returns to its visual alignment target. No extra wait or drop assistance. Same four CL1096 setups and seeds in development.

| Setup and optical rebound history | First active seconds / 4 | Later / 28 | Preparation flags / 36 |
|---|---:|---:|---:|
| Original, fixed .8 | 2 | 14 | 3 |
| Original, updating | 2 | 21 | 3 |
| Centered, fixed .8 | 3 | 14 | 0 |
| Centered, updating | 3 | 21 | 1 |

**The setup gained 109610 on the mixed mount even without rebound learning.** The seven later hits attributable to updating were identical before and after the setup change. Zero consecutive active pairs, six missed starts and four quiet held descents per role. No earlier active seconds displaced. The new learner had 25 edge exits vs 22. Each player updates the arm and view estimates.

## Settling and movement

The evaluator measures blade travel and peak speed over 13 overlapping 100 ms windows spanning the half second before release. More than 1 mm of travel or 50 mm/s in any window flags that preparation. Worst first-drop window travel fell from 1.048 to .989 mm on slow, 1.129 to .267 on mixed and 1.076 to .315 on fast. The rigid case stayed near zero. A new later violation appeared on 109603 at 1.005 mm with carry. The initial and sustained checks flagged the same offers. This does not establish physical safety.

Five seconds of setup including the Ready return averaged 14.81° of combined joint travel before and 13.27° after. Median measured jerk per speed rose from 629 to 762 and rapid turns rose from .25 to .35/s. Median active speed changed from 5.89 to 6.07°/s. During matched play jerk per speed fell from 704 to 668 and rapid turns from 2.98 to 2.84/s. Keep as a development candidate only. [CL1123](../cl1123_even_setup/README.md) tests a smoother approach.

Run `python -m scripts.continual.native_batch centered_setup 0 1 2 3`, then `python -m scripts.continual.centered_setup_score`. Reconstruct both original and revised histories. CPU 347.59 s for generation and 171.36 s for replay.
