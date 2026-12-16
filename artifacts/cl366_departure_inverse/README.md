# CL366 · Measured joint effects can steer the departing ball

[Plan](PROTOCOL.md) · [Native probes and inverse](../../scripts/continual/departure_inverse.py) · [Scoring](../../scripts/continual/departure_inverse_score.py) · [Record](results.json) · [Tests](../../tests/test_departure_inverse.py)

**Training diagnosis only.** From each frozen CL346 public cue, reproduce the original commands and native result. For each of 62 contacts try ten paired perturbations of five reference coordinates at two times, always from the same physical state. A probe can fail. Use velocity differences of pairs that contacted in both directions to fit a local map to signed changes in ball velocity. Take one damped inverse step, capped at twice the probe radius. The two departure goals share the same estimated linear drag. The point uses the desired half. The corridor uses the lowest predicted combination of control cost and velocity error among interior net-clearing options. Both use measured simulator separation on the current shot. This costs repeated trials and gives information unavailable in play. The eight original misses carry through unchanged. No teacher selects attempts by their resulting award.

| Method | Legal A / B | Stable A / B | Requested half | Saved / lost |
|---|---:|---:|---:|---:|
| Original | 15 / 23 | 11 / 15 | 34 | 0 / 0 |
| Best fixed probe on other panel | 15 / 22 | 11 / 17 | 31 | 5 / 6 |
| Point inverse | 22 / 26 | 18 / 22 | 47 | 11 / 1 |
| Corridor inverse | 20 / 27 | 17 / 20 | 41 | 11 / 2 |

All 62 original contacts persisted with both inverse steps. The point step moved the exit closer to target on 59, with a positive directional component on 61. Stable means legal at nominal and each of two vertical offsets of 1 mm. The hindsight union of probes and steps rescued ten original losses stably, including eight of 20 own-half faults. The probes alone rescued six losses stably, including five short shots all on panel A. The point inverse improves net legal returns in both groups and merits testing for transfer. No independent streaks, public-only deployment, or benefit of continual learning established here.

The primary inspected the [paired evaluations](https://github.com/modestyachts/ARS/blob/master/code/ars.py#L106-L123) and [reward selection](https://github.com/modestyachts/ARS/blob/master/code/ars.py#L253-L276) of Augmented Random Search. CL366 uses paired directions with a vector outcome and an orthogonal design. It omits reward ranking. Independent reviewer ceiling_critic (Sol 6.2 high) suggested a legal corridor and checked that CL358's single pulse had very little headroom. The primary designed the joint exploration, inverse and comparisons. Agent usage cost unavailable.

Run `python -m scripts.continual.native_batch departure_inverse 0 1 2 3` then `python -m scripts.continual.departure_inverse_score` in the CL161 environment. 3,066 native branches in 112.25 CPU seconds, 42.30 seconds elapsed.
