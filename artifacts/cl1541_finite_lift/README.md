# CL1541 · What can a finite drop buy?

[Protocol](PROTOCOL.md) · [Calculation](../../scripts/continual/finite_lift.py) · [Solutions and nonlinear replays](results.json) · [Tests](../../tests/test_finite_lift.py)

**One of four simulated setups reproduced a powered pair and none found a triple.** Requiring periodic recovery could hide short useful runs. Starting from the first .62 releases of [CL1521](../cl1521_preload_feedback/README.md) instead, permit every pitch position to vary independently during the available motion. Grant perfect knowledge of the ball state and vertical response. A search over this finite timing grid still found little room. This is a diagnostic using simulated mechanics. It never selects an action in play.

## Calculation

Keep pan and roll at the resting reference in the vertical calculation. Compute the central derivative of center height plus vertical flex about that reference with ±.001 encoder-count perturbations, suppressing the discrete reversal wave. Keep the actual initial ball height, downward velocity and flex state. Interpolate at each candidate time between native subsamples. With the schedule fixed, the face height and velocity are affine in the entire finite command sequence. So are the ball's position and velocity under gravity. Require equality of center height plus 26 mm to the ball height at each chosen time, nonnegative downward incoming speed and from contact two at least .05 m/s upward face speed. With incoming downward speed d and lift u the next ascent speed is .62d + 1.62u. Maximize the lowest ascent speed after the opening by linear programming. Impose both 34-count travel limits, eight counts per step and a seven count change of step until the period handover and four afterward with a maximum final step of four before holding.

First impact is the nominal static-plane fall time, shifted by 0, ±.01, ±.03 or ±.06 reads. Try every half read at 6–10.5 reads to contact two and 4–9.5 reads thereafter, before expiry. Extend only those schedules which can already produce 45 mm rises in this approximation, resolving all motion from activation each time. One optimum per feasible schedule. Continuous vertical gravity, fixed clearance and sampled times omit possible intermediate collisions and do not upper-bound all responses.

| Seed | Best minimum rise through second / third / fourth, mm | Powered third schedules / feasible | Powered hits on best third solution in full simulation | Ordinary contacts on that solution / archive |
|---|---|---|---|---|
| 151901 | 79.8 / 47.0 / 27.3 | 4 / 46 | 2 | 3 / 6 |
| 151910 | 61.3 / 38.2 / — | 0 / 8 | 0 | 3 / 3 |
| 151919 | 68.8 / 34.8 / — | 0 / 9 | 1 | 3 / 3 |
| 151928 | 74.4 / 48.9 / 22.2 | 5 / 38 | 1 | 3 / 6 |

## Full movement

Quantize by tracking position within rate, change and next-brake limits. Keep the archived pan, roll and expiry. Reissue each solution with [CL1294](../cl1294_sliding_impact/README.md) spin, friction, flex and nonvertical pose, including the signed shoulder disturbance. Use the ordinary powered criterion, strictly above 50 mm/s upward lift and ≥45 mm rise from the second hit, before expiry. All original contact vectors reproduce within 1e−8. Ordinary contacts include the initial passive drop and dying hops.

The archived player already earned the pair on 151901, but lost it under two of six [CL1517](../cl1517_contact_budget/README.md) arm and spin conditions. The vertical solution preserved it on all six. Its nominal third strike was only 7 mm inside the rim. On 151928 the highest rated pair fell just below 45 mm in the full model. Even selecting after reissue among **all** saved schedules found no nominal pair on another rig. The best second-only solutions all powered the second hit but none powered the third. No evidence for starting a new motor from these schedules. Other phase grids, body responses, launch energy and later contact laws remain open. No real restitution inference.

Run `python -m scripts.continual.finite_lift` with the output absent, SciPy, C++17 and one numerical thread. Generation took 6.68 CPU seconds including children. The tests independently integrate the ballistic arcs and check the command limits.
