# CL1706 · Alternating flight times cannot sustain the modeled .62 rebound

**None of four simulated arms cleared the two launch requirements.** Switching between short and long flights reduced the minimum required restitution by at most .00093 in the deliberately generous model. The lowest requirement across setups still exceeded .6249. This extends [CL1703](../cl1703_moving_patch/README.md) beyond equal times, with different contact phases and a fresh choice of where on the blade to land on every strike.

For the direct learner, prioritize retaining the energy of the initial drop and recovering useful motion for the next strike. Do not spend weak-drop practice on learning a steady alternation under these assumptions. A strong first hit, a finite pair or a loss after using up travel can still occur. Before applying the limit to an actual arm, measure response and restitution at comparable incoming speeds, points and blade angles. Neither is identified here.

[Protocol](PROTOCOL.md) · [Dynamics and bound](../../scripts/continual/unequal_flights.py) · [Screen](../../scripts/continual/unequal_flights_score.py) · [Summary](results.json) · [Tests](../../tests/test_unequal_flights.py)

## Why extra recovery time costs lift

Use the four settled [CL1521](../cl1521_preload_feedback/README.md) references from [CL1537](../cl1537_arrival_skill_lever/README.md). Alternate durations n and m reads at 30 Hz, n ≤ m. Require 4–18 reads, an integer total and both contacts on native CL1277 substep endpoints. There are 48,056 phase and spacing records per setup including symmetry-related equal cases. Ballistic height and descent constraints reject 1,369 of them.

Let z be the contact height change between the start and end of the shorter flight. Starting launch velocities are gn/60 + 30z/n and gm/60 − 30z/m. Incoming downward speeds at those same two contacts are gm/60 + 30z/m and gn/60 − 30z/n. For restitution e each requires upward surface speed (launch − e × incoming)/(1+e). Allow any z giving both launches at least 45 mm rise and both descents nonnegative. These relations also hold on averaging many pairs with different commands and changing impact heights because total height change over a closed sequence vanishes.

When n ≥ e m, weight the first required speed by (n − e m)/[(1−e)(n+m)] and the second by the complement. The height terms cancel, leaving

    g/120 × [(n+m)(1−e)/(1+e) + (m−n)²/(n+m) × (1+e)/(1−e)].

The second term is the extra demand from unequal intervals at fixed total time. If the first weight would be negative, use the second launch alone at the lowest allowed z.

## Test both contacts

At each pair of phases maximize the weighted center speed via a linear program on the phase-average commands. Keep CL1703's pitch response, roll, center flex modes and 34-count position limits in both frames, eight-count step and four-count step change across every boundary. These limits survive averaging and the linear center response commutes with averaging. Add up to 58.95 mm/s at each encounter, granting fully favorable angular velocity at an offset within 50 mm even when incompatible with the center movement. Pan adds zero vertical speed in this approximation. Allow different ideal impact locations without modeling delivery to either. The separate .05 m/s minimum is omitted.

| Setup and records | Equal weighted speed / demand | Unequal weighted speed / demand | Unresolved at .62 after weighted test | Relaxed minimum e, bracketed | Equal e feasible in relaxation | Largest possible reduction |
|---|---:|---:|---:|---:|---:|---:|
| [151901](151901.json.gz) | 94.15% | 96.43% | 0 | .6377–.6383 | .638198 | .000449 |
| [151910](151910.json.gz) | 84.53% | 86.58% | 0 | .6684–.6690 | .669046 | .000578 |
| [151919](151919.json.gz) | 98.08% | 100.70% | 36 | .6249–.6255 | .625926 | .000928 |
| [151928](151928.json.gz) | 78.35% | 81.32% | 0 | .6894–.6900 | .689493 | .000003 |

Each percentage is the best upper bound across records in that group. Refinements use separate optimization. On 151919 the 5.31 and 7.69 read combination appeared to have 2.81 mm/s to spare. Its shorter launch had only 11% weight. [Requiring both launches](MARGIN.md) with one shared command sequence and one average height change eliminated all 36 cases. Even the best among these 36 fell 82.9 mm/s short on its worse contact. That last gap applies only to the survivors of the first screen.

For each timing, any valid weighted speed bound B implies e ≥ (weighted launch − B)/(weighted arrival + B). Minimize that ratio over both height endpoints. Tighten weak certificates using the weights implied by optimizing the smaller surplus. A feasible solve in this relaxed model gives the other end of the bracket. Independently solve a single [equal-time control](EQUAL.md) per setup using explicit launch variables. Its upper threshold minus the global lower bound gives the last column. This compares timing choices only inside the relaxation. Optimistic steering, generous rotational velocity and a height change unconstrained by the arm could conceal larger differences in actual play.

[Two-contact code](../../scripts/continual/unequal_flights_margin.py) · [Bounds](margins.json.gz) · [Equal check](../../scripts/continual/unequal_flights_equal.py) · [Relaxed witnesses](equal.json)

## Limits and audit

The result covers alternating spacings with repeated phases in the steady linear model. Three different spacings, fractional total periods, arbitrary phase drift, transient recoil, lift from nonlinear tilt and friction, spatially varying blade flex and landings beyond 50 mm remain open. Small changes to the assumed dynamics could matter near the boundary. This is an offline capacity test. No learned controller, real surface estimate or hardware decision follows.

For each total and contact-read separation solve a seven-by-seven grid of objectives using SciPy's bundled HiGHS interface. Bound omitted objectives by blending inequality duals, projecting to the allowed sign, and adding the worst stationarity residual over the command box plus 10⁻⁹ m/s. The physical response is evaluated at each actual phase. Re-solve unresolved cases and all reported weighted maxima directly. The largest direct bound gap was below 3.4 × 10⁻⁹ m/s. These are floating point checks. Per-setup archives use the column order in the summary. The independent tests verify examples of both direct and interpolated bounds, ballistic closure, all saved equal-motion witnesses and the two-contact result on a subset using launch variables.

Verify hashes first and regenerate in a separate copy retaining Markdown but removing the generated CL1706 data. Use SciPy 1.18.1 and separate processes for each run. Final generation took 26.60, 3.78 and 1.07 CPU seconds. One initial supplement failed because two solver instances requested different thread counts. Initializing on one thread fixed it. After moving solver option assignment outside an assertion, a repeat reproduced all four archives byte-for-byte and all other numerical outputs apart from timings. Eight tests passed in 2.65 CPU seconds. About 80 CPU seconds including prior passes, inspections and tests.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --check artifacts/cl1706_unequal_flights/files.sha256
.venv/bin/python -m scripts.continual.unequal_flights_score
.venv/bin/python -m scripts.continual.unequal_flights_margin
.venv/bin/python -m scripts.continual.unequal_flights_equal
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_unequal_flights.py
```
