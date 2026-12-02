# TT304 tests coupled bounce and loft for high opening deliveries

**The new far-stroke family did not generate a certified high opening.** Across 12 paired high-target assignments both variants received a legal feed, then delivered 12 physical fallback balls. Each verified 648 high candidates with a legal isolated bounce and certified none against the assigned high trajectory gate. All four moderate control events were unchanged. Keep the original opponent without promoting this proposal family. [Complete commissioning outcomes](results.json) · [Native paired action, event and planning tapes](points.json.gz)

## What the stock candidates were doing

The first four high assignments from TT300 were reissued with the original arm stationary and the original far planner. The added observer did not change their commands, placements or native events. It saved every mechanically approached high finalist and recovered its unchanged native, isolated outgoing trajectory after the point. All 216 had legal first bounces. On the 200 candidates that crossed their requested depth, center height was **1.051 m median**, **.249 m below their requested height**, with an observed maximum of 1.232 m. None reached the bottom of its requested high cell anywhere in that cell’s depth shell, even before testing x, incidence or timing. Median first bounce y was −.691 m.

By contrast the five actual later TT298 high flights bounced at y −.465 to −.328 m, nearer the net, then reached their true heights after approximately .22–.32 s of rebound. The recorded vertical velocities immediately before their legal first bounces were −3.33 to −3.63 m/s. These are actual departures and crossings, not fitted stock arm targets. The comparison explains why a legal bounce alone was insufficient and motivated changing bounce timing and loft jointly. It does not make bounce location alone causal. [Stock candidate paths and five genuine later reference flights](candidate-calibration.json) · [Earlier rank-only negative](../tt300_height_rank_trial/README.md)

## A different proposal, not a different physical gate

The alternate estimates the incident vertical speed needed to cross the requested high cell at a sampled post-bounce age. It then solves an approximate damped fall for two distinct families, a flatter direct arc and a slower lob. The horizontal departure is coupled to the pre- and post-bounce time so both arcs aim for the requested x/y without forcing the stock fixed-offset bounce heuristic. Vertical retention and post-bounce ages span the actual later references. All of this is a cheap seed for a mechanical shot. From that point onward both sides use the same stock impulse-to-face conversion, spin-producing tangent drive, exact motor/geometry clamps, unmodified compiled ranker, native far approach, legal first bounce, and same independent high flight geometry, approach and clock gates. The ball state is never assigned by an evaluator. Only high target proposals use the alternate; controls and fallback run the stock code.

The presealed slate comprises 12 high and four moderate first requests selected without outcomes from four earlier measured release rosters. No measured release or exact physical fingerprint used in TT300 enters. Subsequent random seeds are new. Both conditions share the actual launch and independent draw, exact pre-plan far state, original fixtures and a near arm issuing zeros throughout. Each condition receives the same grid size and cap of 18 verified finalists per option per planning pass. A meaningful advance required two actual new exact high deliveries on distinct starts, no new far delivery loss after a legal feed, and event-identical moderate controls. [Protocol, IDs and physical input pins](protocol.json)

| Actual commissioning result | Stock | Inverse arc |
| --- | ---: | ---: |
| High starts | 12 | 12 |
| Legal high-start feeds and subsequent far deliveries | 12 | 12 |
| Selected or incidental certified high arrivals | 0 | 0 |
| High-start fallback balls | 12 | 12 |
| Verified isolated high finalists and legal first bounces | 648 | 648 |
| Isolated impact grid rows on those 12 starts, including fallback | 204,120 | 204,120 |
| Complete 12-point high subset CPU | 20.80 s | 20.20 s |
| Moderate-start legal deliveries | 3/4 | 3/4 |

The single moderate far delivery failure followed a legal feed and was shared. No loss was added. The CPU readings show feasible cost at an equal practical work budget, not a repeatable efficiency gain. There was no training, added candidate budget, extra outcome-selected attempt or change to the main TT273/296/297 line.

The first four assigned high pairs were re-observed without changing any action, event or placement. Both families produced 216 mechanically verified candidates. The inverse family actually moved in the wrong direction among those finalists. Median bounce y went from −.700 to −.822 m, requested-depth crossings fell from 189 to 122, and their median height fell from 1.091 to 1.045 m. Two original paths reached the minimum geometric height somewhere in the depth shell without passing the full exact gate, and no inverse path reached even that height. This is an isolated native candidate diagnostic, not an extra set of delivered shots. Taken together with TT300, it is reason to leave this far adjustment aside. The only demonstrated high deliveries remain the five actual later successes under the original law. [Exact matched candidate receipts](matched-candidate-heights.json)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt304_high_arc diagnose
python -m scripts.experimental.tt304_high_arc seal
python -m scripts.experimental.tt304_high_arc run
python -m scripts.experimental.tt304_high_arc report
python -m scripts.experimental.tt304_high_arc followup
python -m pytest -q tests/test_tt304_high_arc.py
```
