# CL1502 · Can previous drops teach the arm under changing releases?

Preregistered development test of the practiced [CL1442](../cl1442_renew_motion/README.md) motor at checkout 4969f9c2. No qualification, hardware, sealed rosters or policy tuning. [CL1467](../cl1467_gentle_release/README.md) compared separate initially unspun and spinning panels. [CL1343](../cl1343_hand_release/README.md) challenged visual posture learning with correlated hand drift and spin. Here one session contains both release styles, and the learned state of interest is the arm's response to previous joint commands. The hypothesis is that this experience still helps on a different release, even when the contact response changes independently.

## Locked comparison

Use four CL1420 installations with the first mount angle fixed throughout, original actuator, placement, flex, disturbance sign and camera schedule. Use new development seeds 150201 + 9g + j for installation g = 0…3 and offer j = 0…4, followed by the usual j = 8 held ball. Draw heights in integer mm from [211,259) with NumPy default_rng(150200) in a 4 × 9 array. Use a single chronological actuator per player and installation with all preparation, idle frames, release checks, hand clearance, authority, exposure, expiry and settling intact.

| Offer | 1 | 2 | 3 | 4 | 5 | Wait |
|---|---|---|---|---|---|---|
| Release | A | B | B | A | A | Held |
| Rebound | X | X | Y | Y | X | None |
| Switch | First | Release | Material | Release | Material | |

Gentle A in rooms 0 and 2, spinning A in 1 and 3. B is the other style. X = .84 in 0 and 3, .62 in 1 and 2. Y is the other level. Draw independently per seed, using default_rng(1502000 + seed). Drift along the handle and transverse rotation share a sign, negative in 0 and 1 and positive in 2 and 3, held across styles. Gentle magnitudes are uniform 10–45 mm/s and 0–6 rad/s. Spinning magnitudes are uniform 45–103 mm/s and 12–35 rad/s. In each case draw two further rotations uniform ±1 or ±4 rad/s respectively. These are stress distributions informed by earlier simulations and qualitative approach motion. The user's actual spin is unknown. The hidden changes are in distributions, with fresh height, drift, spin and observation noise on each release. Check simulated approach and flight overlap with the eight public Desk 65 records using CL1342.

Compare the unchanged CL1442 arm updates from public joint receipts to the same player retaining the original table profile. Both have identical public wrist initialization, online camera handling and within-drop revision. Neither is told the assignment or switch. Require matching first traces and audit response updates, issued actions, actuators, authorization and inactivity of waits. Grade consecutive hits after contact one with >50 mm/s upward paddle speed and ≥45 mm rise, stop at first failure. Also show thresholds 35–55 mm, first and subsequent attempts, restored conditions, reaches 1/2/3/4/8, saved and displaced runs and openings. Match five-axis issued and simulated measured movement at shared active timestamps including rapid reversals, speed and jerk per speed. Record movement after the final command on common observed holds.

A useful signal requires positive net hits after removing the best installation, positive gains on release switches and on material switches separately, no fewer hits on restoration, no displaced first powered successes, no added missed activations or false grants, and no increase in measured rapid reversals or mean jerk per speed. Otherwise stop. No tuning or extra rosters. Switching contrasts are paired online vs frozen under each condition. The chronology alone cannot identify a causal effect of the assigned release or material. No claim of unpracticed transfer or table retention.
