# CL1743 · How much can calibration actually fix?

**The combined change helped on every earlier setup and only one of the four newer setups.** On the newer panel that one setup started with a large, consistent drift. Elsewhere it was easier to learn a spurious correction from the last few releases. In this simulation spin accounted for about 89% of the first sideways departure variance due to velocity and spin on the new panel. Learning from ordinary drops has to separate a persistent error from a single unusual event.

[Plan](PROTOCOL.md) · [Local comparison](../../scripts/continual/flight_factors.py) · [Results](results.json.gz) · [Common mixture](COMMON.md) · [Code](../../scripts/continual/flight_factors_common.py) · [Full results](common.json.gz) · [Chart source](../../scripts/continual/flight_factors_plot.py) · [Tests](../../tests/test_flight_factors.py)

![Speed averaged over matched release variation and expected lift difference](release_mix.svg)

### Intervention

Use the [CL1741 histories](../cl1741_timing_margin/README.md). Keep the release position and height, preparation, arm, contact mechanics and recorded joint movement fixed. Correct the position one read into the fall when changing the horizontal velocity. Compare every horizontal velocity with every spin drawn on that setup. Verify the original combination against all contact times, paddle speeds, rises, heights, awards and the independently recorded first outgoing sideways velocity. The probe changes one output slot from radius to velocity after the calculation. Use the original radius check inside the physics. Keep unstarted drops and early expiry.

The original six-by-six comparison mixes setup variation with chance differences in release distributions. [Follow-up](COMMON.md) uses the same 24-by-24 velocity and spin distribution at each setup of a panel and includes calibration alone. All earlier six-by-six comparisons are exact subsets. A recorded command does not react to the changed images or update future preparations under that alternate history. These are controlled mechanical calculations on 48 drop contexts. The crossed cases are dependent. Fractional lift totals represent expectations over that distribution.

### What an idealized observer could predict

Take the conditional mean for each exact drop context, and then separately for each known velocity or spin within context. Compare root mean squared error of first outgoing sideways speed in mm/s. Each expectation integrates uniformly over the unavailable release components. Context includes the exact arm and issued movement. This gives an optimistic error for those information sets on this finite mixture.

| Original motor | Context alone | Also know velocity | Also know spin | Spin share of within-context variance |
|---|---:|---:|---:|---:|
| Earlier, local mixture | 39.85 | 36.05 | 16.98 | 81.8% |
| New, local mixture | 60.48 | 57.17 | 19.73 | 89.4% |
| Earlier, common mixture | 44.60 | 39.89 | 19.96 | 80.0% |
| New, common mixture | 61.03 | 57.49 | 20.48 | 88.7% |

For the new common mixture, conditional velocity, spin and interaction contribute 420, 3,305 and less than .01 (mm/s)². The simple [contact model](../../scripts/continual/sliding_impact.inc) has an approximately additive tangential impulse in this regime. Spin magnitudes, grip, friction, contact geometry and flex are simulated. These fractions depend on the sampled ranges and physics. They cannot be applied to a user's arm without measurement.

### What survives the same release distribution

Use the mean signed first outgoing speed for each context across all 576 pairs, then take magnitudes and average across drops two to six. This isolates persistent drift under the sampled distribution. Show total powers across 24 drops and expected number reaching two or three under the 45 mm rule. The minimum is the sum of per-drop minima at 45 mm.

| Panel | Player | Later drift mm/s | Expected 45 / 50 mm | Pairs / triples | Minimum |
|---|---|---:|---:|---:|---:|
| Earlier | Original | 54.81 | 33.85 / 32.45 | 9.59 / 1.69 | 16 |
| | Calibration | 30.76 | 36.90 / 34.19 | 12.10 / 2.00 | 19 |
| | Combined | 30.26 | 37.93 / 36.88 | 11.53 / 3.36 | 22 |
| New | Original | 30.48 | 25.71 / 24.48 | 5.32 / .68 | 18 |
| | Calibration | 27.51 | 25.98 / 24.73 | 5.62 / .53 | 16 |
| | Combined | 26.70 | 26.21 / 25.33 | 5.59 / .69 | 17 |

The new combined player's later bias changed from 23.9 / 10.3 / 13.4 / 74.3 to 26.6 / 22.0 / 20.7 / 37.5 mm/s. The 45 mm changes were −.11 / −.08 / −.55 / +1.24. Removing the strongest setup erases the apparent gain. Even setting spin to zero at the original velocities changed the new original score from 26 to 26, with two powers gained and two lost. The combined score rose 27 → 28. Spin explains a large share of first departure variability. It does not by itself explain every failed lift.

A useful next comparison would infer what is stable from the stationary camera, wrist and joint estimates first. Use surprising flight data immediately for the current movement. Let corrections retained for the next preparation depend on agreement with independent evidence. Test retention and motion, including quiet setups where learning an unnecessary correction is costly. Keep this grader outside any player.

From the repo root in the [CL1725 environment](../cl1725_preparation_effect/README.md), with the generated files absent, run in order. The two numerical comparisons took 2.65 and 17.71 CPU s. The plot uses Matplotlib.

```sh
.venv/bin/python -m scripts.continual.flight_factors
.venv/bin/python -m scripts.continual.flight_factors_common
.venv/bin/python -m scripts.continual.flight_factors_plot
.venv/bin/python -m pytest -q tests/test_flight_factors.py
```
