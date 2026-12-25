# CL990 · When the ball moved with the hand

[Protocol](PROTOCOL.md) · [New exposures](../../scripts/continual/descent_shape.py) · [Offline decisions](../../scripts/continual/descent_shape_score.py) · [Results](results.json) · [Simulated controller replay](../cl991_descent_replay/README.md)

**A check for downward acceleration blocked 98924 and two more incorrect grants in the same simulated camera setup. It still accepted hidden support and substituted objects.** It is an additional diagnostic veto. It cannot establish that a person has let go.

On 98924 the existing guard accepted both views at a host read 267 ms into a held descent. Both tracked hand edges appeared to move upward while the ball moved down. Five external marks from the first detected motion through this read gave apparent downward acceleration **−1.43 m/s²**. The simulated hand lowered the ball at constant speed and came to a stop. The [CL816](../cl816_release_identity/README.md) upper bound on displacement did not reject this event.

Fit a quadratic to available vertical pixel coordinates using each exposure timestamp. Use the first five measured radii and a nominal 20 mm ball radius for scale. Reject acceleration under half gravity, including deceleration. In the main diagnostic, insufficient evidence leaves the existing decision unchanged. The stricter comparison vetoes that uncertainty too. Neither can authorize a new release. The threshold and model are assumptions made after observing 98924.

| Simulated panel | Genuine grants / genuine offers before and after | False grants before → after |
|---|---:|---:|
| CL984 recall | 44 / 48 | 0 → 0 |
| CL987 chain | 31 / 36 | 0 → 0 |
| CL989 chain | 31 / 36 | 1 → 0 |
| New poses, 98924 acquisition seed | 10 / 16 | 1 → 0 |
| Same poses, independent acquisition seeds | 11 / 16 | 1 → 0 |
| CL872 challenge | 14 / 32 | 19 → 15 |

The two new panels share 16 held poses. Each has a free drop and a carried descent. Use the 98924 camera geometry and lighting assumptions, stationary nominal arm, no preparation motion, separate external and wrist acquisition times. Both newly rejected cases were carried, 99006 with reused acquisition and 99002 with independent acquisition. Only 18 of 32 genuine trials were accepted before nominal arrival. Requiring three marks for every decision would reject 28 previously accepted genuine starts across CL984–989 and one more in the new panel.

On [CL872](../cl872_local_contrast/README.md) the continued upper bound alone and the acceleration check alone each left 15 of 80 negative trials accepted. Combined, **12 of 80** remained, including three hidden supports and nine substitutions. Five of eight additional visually indistinguishable twins were also accepted. Only 11 genuine releases were timely. A freely accelerating hand, occlusion, perspective effects, blur and changes in release speed remain hazards. These are archived images or offline renderings. No deployment or physical safety conclusion.

Run `python -m scripts.continual.descent_shape` then `python -m scripts.continual.descent_shape_score` with CL989 dependencies. 89.15 Python CPU seconds.
