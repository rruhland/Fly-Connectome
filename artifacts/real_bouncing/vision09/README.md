# Vision 09 · Measuring a rise from the moving face

On 60 held simulated drops, the optical report matched **333 of 351**
qualified rises and returned no unmatched estimates. It counted exactly
on 43 drops. Shifting the reported blade 200 mm sideways removed every
candidate on the same tracks. These are simulation results. They do not
establish real tracking precision or prove that a physical impact occurred.

| Estimate | Matched | Extra | Missed | Exact drops | Absolute timing error median / p95 | Absolute height error median / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Minimum followed by 45 mm rise | 311 | 3 | 40 | 28 | 10.42 / 27.08 ms | 29.27 / 38.96 mm |
| Fitted intersection near face | 333 | 0 | 18 | 43 | 1.03 / 4.29 ms | 3.22 / 6.43 mm |

Errors use matched observations only. We interpolate within the 20 Hz
samples. The small timing errors reflect a clean simulation clock.
Real USB exposure timestamps, motion blur, joint lag and mount flex can
all introduce larger errors.

## Count by condition

Each cell shows measured candidates / evaluator rises over four drops.

| Controller | Nominal | Load | Lag | Total |
| --- | ---: | ---: | ---: | ---: |
| Passive | 10/12 | 12/13 | 13/15 | 35/40 |
| CL694 | 37/37 | 23/26 | 27/28 | 87/91 |
| Frozen inverse | 27/28 | 31/32 | 19/21 | 77/81 |
| Selective inverse | 27/27 | 31/32 | 18/21 | 76/80 |
| Cold | 23/23 | 19/20 | 16/16 | 58/59 |

CL694 led on this panel. Selective updates lost one rise to freezing.
The nominal advantage went to CL694 and the loaded advantage went to
both goal controllers. Keep all comparisons. A repeat of the 17
undercounted runs found that 16 of the 18 misses were the last rise.
All 18 had a later capture than the evaluator apex. That alone does
not guarantee a usable center or enough evidence of descent.

## How to interpret an estimate

The [estimator](../../../scripts/continual/bounce_contact.py) excludes
the smeared sample nearest each turn. It fits short ballistic segments
and checks their intersection against the blade pose interpolated from
measured joint positions with the fitted grip rotation. It needs stereo
support near the turn, a plausible face crossing, a visible apex and a
later lower point. Height runs from the face contact plane to that
observed apex. On development drops the first version measured from
the extrapolated intersection, usually below the face. Using the plane
cut median height error from 5.98 to 1.54 mm and removed one extra count.

The model assumes a 40 mm ball, 76 mm face radius and 6 mm half thickness.
Its 20 mm plane tolerance is an attribution heuristic. It cannot resolve
very brief contacts, rim impacts or interference by a hand immediately
at the blade. Short, interrupted or monocular tracks may be missed.
Only the independent evaluator checks physical separation and qualifies
the simulated contact. The report runs after hold or in offline replay.
It has no motor authority and supplies no learning signal.

## Reproduce

Use the project environment beside SO-101-Sandbox as in
[physical practice](../../../REAL_BOUNCING.md). The [protocol](PROTOCOL.md)
was registered at `0fedda105` and the estimator frozen at `6d27ea486`.
The development set is separate from the three held panels.

```powershell
$env:MUJOCO_GL = "glfw"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python -m scripts.bouncing.contact_score dev
.\.venv\Scripts\python -m scripts.bouncing.contact_score nominal load lag
.\.venv\Scripts\python -m pytest -q tests/test_bounce_contact.py tests/test_bounce_practice.py
```
