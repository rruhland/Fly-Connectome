# A table bounce can move the ball beyond the stroke's tolerance

**A 1 mm height change at the start of a deep approach changed the subsequent crossing height by a median 6.54 mm in native simulation.** Reissuing successful teacher movements after those small changes preserved 10 of 14 face returns but only one of 62 rim returns. These are paired perturbations of seven and 31 successes. The counts are too small and the movements too different to attribute the entire gap to the contact surface alone.

The work used historical development paths in simulation. We kept the game physics and deployed learner unchanged. All manipulations of the ball, alternate solver rates, teacher measurements and searches below are offline diagnostics. No qualification starts were used.

## How much uncertainty comes from the simulator?

[TT2217](../tt2217_bounce_precision/protocol.json) used 49 historical deep arrivals from TT2130 and all 12 additional TT2193 ordinary deep replies. For each, compute a reference crossing at y = −1.53 m starting at recorded table separation, without the arm. Independently start from the true incoming state at onset, before the table bounce. In the isolated native flight the maximum absolute crossing height discrepancy was below 3e−13 m. Replacing only position with the public camera estimate raised median absolute height error to 4.20 mm. Replacing only velocity gave 11.52 mm. Removing spin gave 7.37 mm. The complete public packet with zero assumed spin gave 7.42 mm. These errors interact and cannot be added.

The public onset position had median absolute errors of 0.45, 1.07 and 0.61 mm in x, y and z. We applied either sign of a 1 mm displacement in each coordinate to the true incoming state separately, holding velocity and spin fixed. Vertical displacements produced a crossing height change exceeding 2 mm in **118 of 122** trials. Lateral and longitudinal displacements each did so in zero of 122 trials.

[TT2218–19](../tt2219_precision_audit/summary.json) then tested when the incoming ball hits the table relative to the integration clock. We advanced the ball through 0 to 1 step of free flight in sixteenths using a semi-implicit update. A full step rejoined the original trajectory to better than 1e−9 in all measured coordinates after adjusting the clock. Intermediate phases approximate the same continuous path with a different sampling origin. Each row uses the same physical contact settings. The spread is the maximum minus minimum crossing height across 17 phases on one arrival, summarized over the 61 arrivals.

| Isolated rate | Median spread | 10th to 90th percentile | Median absolute response to ±1 mm in z |
|---|---:|---:|---:|
| Native 480 Hz | 29.97 mm | 24.68–37.32 | 6.54 mm |
| 960 Hz | 8.31 mm | 7.37–10.06 | 4.17 mm |
| 1,920 Hz | 2.99 mm | 2.57–3.61 | 1.10 mm |
| 3,840 Hz | 1.54 mm | 1.31–1.82 | 0.89 mm |

The dependence on integration rate implicates discretization of the table bounce as a major source of sensitivity. This does not measure how often the deployed camera produces any given error. Changing rate also changes individual unperturbed flights. The 10th to 90th percentile difference from the native crossing at 3,840 Hz was −15.21 to +8.06 mm. We have no evidence here for changing game settings or extrapolating these tolerances to a physical robot.

## What can the arm tolerate?

[TT2213–14](../tt2214_tolerance_audit/summary.json) repeated all 49 TT2133 delayed teacher picks. For this test only, translate the ball once after the bounce on ascent at z ≥0.84 m. Keep the commands unchanged. The 38 nominal wins reproduced. Counts require a legal return with **both signs** of the stated perturbation.

| Original successes | Lateral ±2 mm | Longitudinal ±2 mm | Vertical ±2 mm | Vertical ±5 mm |
|---|---:|---:|---:|---:|
| Earlier 22 | 13 | 13 | 5 | 2 |
| Held 16 | 15 | 14 | 3 | 1 |
| All 31 rim | 21 | 21 | 2 | 0 |
| All seven face | 7 | 6 | 6 | 3 |

Translating by both signs of the calibrated TT2130 position and timing error at tick six preserved only 2/16 held wins. This is a local sensitivity proxy using velocity at the reference plane. It does not reproduce an actual camera error acting through the policy.

[TT2215–16](../tt2216_vertical_audit/summary.json) ran the same four rounds of 24 proposals per shot with a new objective. Score every proposal at 0 and ±5 mm, prioritize count of wins, then nominal success and average bounded error. This cost three times as many rollouts per proposal. Verify the resulting choices at the same heights as the earlier two controls. Each column requires success on all listed offsets up to that magnitude.

| Teacher | Nominal | Through ±2 | Through ±5 | Through ±8 | Through ±10 mm |
|---|---:|---:|---:|---:|---:|
| TT2133 nominal | 38 | 8 | 3 | 2 | 2 |
| TT2162 face | 7 | 5 | 3 | 2 | 1 |
| TT2215 vertical | 37 | 5 | 2 | 1 | 1 |

Stop this practice objective. Rewarding tolerance alone did not make the current movement family robust.

[TT2230–31](../tt2231_authority_audit/summary.json) changed the incoming height by ±1 mm at onset and let the native table collision evolve. This separate test used the 38 originally successful movements. Eleven of 76 remained legal. The first true upward 60 Hz sample preceded the original arm contact by a median 5.625 ticks. Using the best of 20 single-axis three-tick pulses in hindsight recovered 28 of 65 losses three ticks before that sample, 14 at the sample and 18 one tick later. Only 5/28 displaced held shots were recoverable at the sample. The later pulses sometimes worked better. These finite probes give an optimistic result for the tested menu, and leave other movement families open.

## Why did shared practice stall?

[TT2210](summary.json) found a correlation of −0.963 between pan at onset and eventual lateral crossing. The negative sign follows the arm convention. Wide here means |x| >0.20 m at the true reference crossing. The TT2190 face screen retained 6/15 wide and 20/34 central paths with its assumed acceleration ramp. The TT2133 native teacher, which also used the rim, solved 12/15 wide and 26/34 central after six initial commands. Prepositioning alone does not explain all misses.

[TT2211–12](../tt2212_joint_audit/summary.json) evaluated each candidate on all 31 practice shots and refined one shared adjustment to the direct camera-driven posture and clock. The 527 distinct adjustments covered 30/31 in hindsight. The most successful one returned only five. Starting with 23 earlier winners and using cost on failures returned 3/30 on separate historical arrivals, versus 1/30 with wins alone, 1/30 from random proposals and 2/30 for the TT2105 kernel readout. The two extra wins came in the additional TT2193 block. No variant won any of the six varied TT2081 approaches. The small contrasts passed the two-win comparison but missed the main nine-win threshold. No live promotion.

## Rapid opponent

[TT2220–21](../tt2221_flat_audit/summary.json) tried a faster, lower response on depth requests after previous upward speeds ≥2.92 m/s. Across six searches and 384 verification attempts, eight passed the timed reach and bounce checks, one also met the depth requirement and none met the requested large change. Five searches fell back to ordinary depth generation. The one actual large change, 1.003 m/s on 9990, came from fallback. Stop this combination.

The online learner played the same 12 historical starts, median two, 21 legal returns, one immediate loss, 21/21 physical replies and 3,526 native commands checked. Results included 7/16 multiple changes, 0/5 consecutive multiple changes, 1/9 deep, 3/9 wide, 0/9 optically low and 3/3 high contacts. No reply repeated within all five change thresholds. The depth-generator fallback above is separate from moving to a later target in the partner's list, which occurred zero times.

## Reproduction

Use the checkout virtual environment with PYTHONPATH=.:src, MUJOCO_GL=egl, and one thread each for BLAS, OpenMP and LP. Verify saved evidence with `.venv/bin/python -m pytest -q tests/test_tt2210_wide_access.py`. Full regeneration in a separate checkout with the generated directories absent uses `.venv/bin/python -m scripts.experimental.MODULE` with the corresponding filename.

- TT2210 takes no arguments. TT2211 uses `design` then `run ROLE` for carry, binary and cold. TT2212 takes no arguments.
- TT2213 then TT2215 each use `design` then `run SLOT` for 0 through 3. Follow each with its respective audit TT2214 or TT2216 without arguments.
- TT2217, TT2218 and TT2219 each take no arguments.
- TT2220 uses `design`, `play 3`, `witness`. TT2221 takes no arguments.
- TT2230 uses `design` then `run SLOT` for 0 through 3. TT2231 takes no arguments.
