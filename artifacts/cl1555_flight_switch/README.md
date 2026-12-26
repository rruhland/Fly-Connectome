# CL1555 · Earlier lateral lessons can cost the next powered rebound

[Protocol](PROTOCOL.md) · [Active play](../../scripts/continual/flight_switch.py) · [Verification](../../scripts/continual/flight_switch_score.py) · [Results](results.json) · [Tests](../../tests/test_flight_switch.py)

**Stop carrying the [CL1551](../cl1551_flight_band/README.md) correction unchanged.** Its single rescue on a known launch did not produce a net improvement across 24 fresh releases. It changed 17 preparations per surface and beat the sign-reversed lesson on both. It displaced a previous success under fixed rebound and cost three pairs under the combined law.

## Abrupt reversals in four familiar installations

Play six drops then a held control in each installation. Repeat a direction twice, reverse it twice, restore it twice. Initial direction differs between installations. Heights span the interval 211–258 mm with horizontal speed 36–106 mm/s and deliberately correlated spin 23–36 rad/s on the main axis. Use [CL1514](../cl1514_setup_lesson/README.md) even exposures with irregular host timing. Every player gets its own current observations, direct joint updates, immediate body learning and existing camera memory. Zero holds the additional lateral lesson at zero. Reverse attributes the observed drift to the opposite sign. All three opening trajectories match within each setup and surface.

Repeat the same launches with fixed .62 and [CL1549](../cl1549_impact_law/README.md) speed-dependent dissipation plus radial recoil matched at .62 at 2 m/s in the center. This hypothetical law stays fixed across the panel. The learner sees no law or launch labels. These are paired development simulations. The standard criterion counts consecutive hits after the initial impact with upward paddle speed over 50 mm/s and rise at least 45 mm before expiry.

| Law | Lateral update | Scoring drops | Powered hits | Pairs | Ordinary contacts | Hits by attempt | Rapid turns | Speed °/s | Jerk/speed s⁻² |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| Fixed | Zero | 20 | 20 | 0 | 82 | 4 3 4 3 2 4 | 21 | 17.04 | 569 |
| Fixed | Update | 20 | 20 | 0 | 82 | 4 3 4 3 3 3 | 19 | 16.70 | 577 |
| Fixed | Reverse | 19 | 19 | 0 | 66 | 4 2 4 3 2 4 | 24 | 16.97 | 562 |
| Combined | Zero | 18 | 24 | 6 | 88 | 5 3 4 4 3 5 | 23 | 16.67 | 562 |
| Combined | Update | 20 | 23 | 3 | 90 | 5 4 3 4 3 4 | 26 | 16.20 | 596 |
| Combined | Reverse | 17 | 20 | 3 | 73 | 5 3 4 3 2 3 | 24 | 16.65 | 564 |

Median one, no triples. Movements use the shared active windows across players separately for each surface. Total preparation travel for zero vs update was 81.3° vs 82.1° fixed and 83.3° vs 83.3° combined. No measured smoothness advantage held across conditions. The update gained 0 and −1 powered hits overall, −1 and −2 dropping the best installation. At 35/40/45/50/55 mm the fixed update scored 25/23/20/18/14 vs zero 23/21/20/17/14. Combined gave 26/26/23/21/15 vs 28/27/24/21/17.

## Two failure mechanisms

- On 155532 the adjustment recovered an escaped ball under both laws. On 155515 fixed it brought the second contact from 42.4 to 30.1 mm off center and added an ordinary contact. Yet paddle speed fell from 159 to 141 mm/s and rise from 47.7 to 43.9 mm. A preceding release with no activation or drift lesson left the +1.99° compensation intact. Merely getting closer to the center can lose lift.
- On combined 155511 the second drop benefited. On 155530 the first reversal cost a pair. On 155505 after restoration the stale −1.42° compensation produced +8.53 radii/s of measured drift, inside the tolerated interval. The same compensation carried into 155506. Both lost a pair despite seven and nine ordinary contacts. Their third rises were 33.0 and 44.1 mm. The 155506 estimate exceeded the interval after the last scored attempt.

Every arm missed activation on 155514 and 155522. Keep them in the denominator. No grants on 24 holds. The independent reader reconstructed 3,188 active decisions, 24,384 simulated actuator receipts and 481 impulses, including the friction-dependent motion. See [CL1557](../cl1557_flight_exchange/README.md) for fixed motion tests and [CL1560](../cl1560_exchange_credit/README.md) for the live arm-memory controls.

For reproduction in a disposable checkout without generated outputs, run `python -m scripts.continual.flight_switch G` for G from 0 to 3, then `python -m scripts.continual.flight_switch_score`. Generation 780.77 CPU seconds, verification 55.93 including children. Excludes exploratory partial checks. No physical trial or deployment change.
