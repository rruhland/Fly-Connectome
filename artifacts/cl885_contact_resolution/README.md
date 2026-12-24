# CL885 · Ten of 16 optimized returns depended on the integration step

[Protocol](PROTOCOL.md) · [Diagnostic engine](../../scripts/continual/contact_resolution.py) · [Scorer](../../scripts/continual/contact_resolution_score.py) · [Evidence](results.json) · [Tests](../../tests/test_velocity_space.py)

**Do not teach the CL883 choices as reliable solutions.** With higher damping, the optimizer found nominal wins on 16 of 24 incoming shots. Only six survived at the finest resolution, with no new wins. All 21 nominal wins by the original stock player survived, with one new win. The high damping challenge itself remained difficult. Unmodified movements won zero at every resolution.

## Perturb only a short time window

Run 1,920 simulations including both responses and both movements on all five heights. For each, use the recorded [CL884](../cl884_motion_reuse/README.md) first contact to subdivide 16 original physics steps, starting four whole steps before the first colliding step. With a missed contact use that movement's nominal height clock to place the window. The first implementation assumed a timestamp existed for every attempt and stopped. Misses now remain in the denominator. Check that first contact and separation are inside the window on all readable attempts.

The temporary engine gives each worker its own copy of the model. Hold the original motor command at the original time for all subdivisions. Update force limits, aerodynamic forces and dynamics at the finer step. The world outside this window uses the original step. All 480 original-resolution checks matched CL884 for contact time, departure velocity and legality, including misses. This changes the dynamics of the whole system briefly. It does not isolate a single collision formula or establish the correct physical response.

| Medium, selected commands | Native | 2× | 4× | 8× |
|---|---:|---:|---:|---:|
| Legal nominal / 24 | 16 | 5 | 6 | 6 |
| Legal at all heights / 24 | 1 | 3 | 3 | 3 |
| Legal total / 120 | 36 | 25 | 25 | 25 |
| Contact / 120 | 116 | 116 | 116 | 116 |
| Median velocity difference from nominal height, m/s | .501 | .252 | .189 | .148 |
| Median velocity difference from preceding resolution, m/s | — | .176 | .099 | .043 |
| Changed legal outcome vs preceding resolution | — | 19 | 8 | 2 |

Compute velocity differences as Euclidean magnitudes on launches and heights readable at every resolution. The height comparison uses the four perturbed heights against the corresponding nominal one. Variation decreased on 79 of 92 paired perturbations. All 116 common contacts enter each adjacent resolution comparison. The primary criterion passed. Native step sensitivity accounts for a substantial share of observed fragility in this search. The remaining spread can also reflect actual differences in the earlier table bounce and incoming state. Agreement on totals between 4× and 8× hides two changed outcomes.

| Controls | Nominal native → 8× | All five native → 8× | Median height variation, m/s |
|---|---:|---:|---:|
| Stock, original | 21 → 22 | 18 → 20 | .184 → .110 |
| Stock, selected | 23 → 22 | 15 → 16 | .384 → .180 |
| Medium, original | 0 → 0 | 0 → 0 | .218 → .099 |

Keep native scoring. Separate recognition of a change from learning what movement works. Test whether public estimates of *effects* survive plausible changes of physics before treating individual win labels as skills. No player update, live session, hardware or qualification evidence.

Run `python -m scripts.continual.native_batch contact_resolution 0 1 2 3` then `python -m scripts.continual.contact_resolution_score` in a disposable checkout with CL884 dependencies. Recorded CPU 65.86 s for completed runs, excluding aborted instrumentation attempts.
