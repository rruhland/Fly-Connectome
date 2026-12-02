# Extend the fixed-stock receiving challenge beyond the historical core

TT261 keeps the same fixed SO-101 and native referee. Its powered far opponent can send genuine balls to both wings, a higher center band, and a lower band farther up the table. The extension is **proof of deliveries into useful new sectors**, not proof the learner can legally return them or that every location in a sector is reachable. The clearest new successes were the left wing at x = −.410 m and forward-low at z = .908–.967 m and y = −1.243 to −1.098 m. [Sealed primary assignment](protocol.json) · [Physical commissioning](stationary.json.gz)

## Target law and physical admission

The live draw weights are fixed at 40% core and 15% each left, right, high and forward-low. Every new physical far reception draws its sector independently and sets a continuous target within that sector, using a separate opening seed or the later reply seed and index. The four new sectors choose among attained positive stock-motion anchors tiled by space and independently jitter their requested x, y, z and pace. The bounds below classify the **post-bounce arrival**, not where on the table the first bounce lands. The core uses the original TT256 approach law and atlas. A stationary diagnostic can preassign the first sector without changing how the target coordinates are drawn. [Opponent](../../scripts/experimental/tt261_sector_opponent.py)

| Sector | Gate x, y, z (m) | Eligible TT259 samples / distinct target tiles | Primary legal, exactly supported openings |
| --- | --- | ---: | ---: |
| Core | TT256 signed and timed support | Original atlas | 4/4 |
| Left | x −.411…−.324, y −1.650…−1.285, z .965…1.160 | 8 / 4 | 4/4 |
| Right | x +.324…+.427, y −1.650…−1.300, z .925…1.160 | 5 / 3 | 2/4 |
| High | x −.240…+.220, y −1.670…−1.310, z 1.157…1.263 | 96 / 35 | 1/4 |
| Forward-low | x −.245…+.245, y −1.255…−1.020, z .890….990 | 18 / 10 | 3/4 |

Each new target must receive a genuinely powered far strike, a legal native first bounce, and a following flight moving inward through a signed TT259 blade-face patch. The new patches use only independently executed stock actuator routes with clearance at every prior simulated substep and a directly probed ball ingress. The analysis uses a 30 mm central face radius, a velocity direction close to one of the probed ingress rays, and checks both context time and target deviation. A verified static local ingress-neighborhood approximation does not establish that the near arm can attain the pose from a different moving recovery state, or that the near paddle at that pose can produce a legal outgoing impulse. We use finite supported neighborhoods and do not infer that the entire rectangular sectors are filled. Far candidate scoring uses exact native TT253 first-bounce checks. A refresh or rescue may search the same target again. It never issues another draw, shifts an outer request into core, or removes an actual fault. No near player input or control changes. [Independent native stock routes](../tt259_stock_sweep/README.md) · [Compiled native bounce checks](../tt253_bounce_screen_speed/README.md)

The original run used four release-disjoint measured openings, played across all five assigned sectors with new target seeds. Of 20 points, 14 produced legal incoming balls. All 10 new-sector offers crossed the exact intended independent patch. The four mature core deliveries fit the TT256 support. The right region attained x = +.362 m in two deliveries. The successful high delivery entered at z = 1.160 m. Three higher primary requests near z = 1.24–1.25 m produced no certified far stroke, despite many candidate flights with a legal first bounce. Two right requests and one forward-low request likewise had no acceptable sector path, even though their conditioned planners checked many possible native first bounces. Some high candidates met the sector geometry but not timing or proximity to the actual requested patch. Nothing here proves those requests physically impossible.

## One bounded second search

The optional refinement keeps all sector weights, targets and qualification thresholds fixed. Only if the primary right, high, or forward-low planner finds no acceptable stroke does it search additional far lift, lateral bearing, pace and first-bounce recipes for the **same target**. Each invocation considers at most 52 additional exact native approach checks and cannot use the core as a substitute. [Refined opponent and independent comparison](../../scripts/experimental/tt261_sector_refinement.py) · [Sealed refinement comparison](refined-protocol.json) · [All original and refined native points](refined-stationary.json.gz)

| Stationary assignments | Initial legal | Second-search legal | Initial / second-search exact contract |
| --- | ---: | ---: | ---: |
| Reissued right, high, forward-low, 12 starts | 6 | 7 | 6 / 7 |
| Three fresh measured feeds crossed with the same fixed target within each requested sector, 9 starts | 3 | 4 | 3 / 3 |

On the old inputs the sole new legal opening was 8892 high. It entered the same predicted timed independent stock patch at x = −.145 m, y = −1.613 m and z = 1.187 m, with no change to the desired 1.236 m high target or its tolerance. The fresh high target was identical across all three new release recordings. The second search produced one high legal flight on 2888. It entered the same timed patch at z = 1.169 m, but its point of crossing was **1.29 mm beyond the strict depth-tolerance limit**, so is retained as a target-accuracy miss, not an exact contract success. The other new high start with a legal feed had no qualified far stroke, despite many legally bouncing candidates. The last feed was long before any legal far stroke could be attempted. All nine previously legal sparse-sector paths still supplied legal balls, and eight repeated their actual native events exactly. The refinement took 15.34 CPU seconds over nine fresh stationary points versus 5.84 for the primary. [Physical support versus target error audit](refinement-check.json)

The refinement is usable for a small active frontier assessment where substantial hard-sector non-deliveries are expected and included. It did not improve right or low delivery counts in these assignments, and fresh exact contract compliance did not increase. It is not a reason to declare consistent full-range skill or to replace the established TT256 course. The next moving-arm grade should distinguish a far non-delivery, an actual timed in-sector arrival, target drift, early physical contact and a legal return. Keep the held launch and reply seeds separate from all of these qualification points.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.experimental.tt261_sector_commission run
python -m scripts.experimental.tt261_sector_refinement run
python -m scripts.experimental.tt261_sector_outcomes
python -m pytest -q tests/test_tt261_sector_opponent.py
```
