# CL1432 · Why does the simulated arm dip when Reactive 8 lifts?

[Protocol](PROTOCOL.md) · [Diagnostic](../../scripts/continual/opening_phase.py) · [Replay](../../scripts/continual/opening_phase_score.py) · [Results with all starts](results.json) · [Tests](../../tests/test_opening_phase.py)

**The target time explains the opening direction on all 32 simulated drops.** [CL1420](../cl1420_as_placed/README.md) prepared for the following encounter. The archived [Reactive 8](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/README.md) attempts requested lift immediately. This resolves the sign question in [CL1427](../cl1427_onset_response/README.md). It leaves a real gap in the evidence. Those recordings never tested how the physical arm responds to the new player's dip and reversal.

## Change only the time given to the motor

Use the same initial public approach forecast, incoming speed, arm estimate, joint limits, activation reference and learned readout. The [active code](../../scripts/continual/next_flight.cjs) uses an initial rebound ratio of .55 even when the optical observer carries a different estimate. Thus the time to the next encounter equals the first approach delay plus twice .55 times the incoming speed divided by the fitted gravity magnitude. The [pitch readout](../../scripts/continual/lift_choice.cjs) receives this interval in 30 Hz exchanges. Its time-dependent coefficients come from earlier bounce practice.

Replaying this path reproduced **32/32** first horizons, recovery blends, pitch targets and issued changes, including independent limits. The median forecast horizon was 258 ms and the projected first target was −8.92 mm. Supplying the first approach delay alone gave 32 ms and +6.13 mm. Every sign flipped. This is a first-decision diagnostic. The shorter horizon changes what a learned feature means. No altered command was executed and there is no performance claim for it.

The first upward target increment followed the dip at median 100 ms, after first contact in every simulated case and before every available current optical revision (31, median 200 ms). It came before a simple camera confirmation of the first low on 29/31 and on the same read twice. One start had neither confirmation nor revision. This is evidence for preparation from the approach, without waiting for a visible rebound. The ninth offer in each room was an inactive hold.

## When did movement reach the ball?

Use [CL1187](../cl1187_low_pose/README.md) visible lows from the side camera, subtract 40 ms from the host frame stamp, and retain the first read confirming each trough separately. Times are milliseconds after activation. Positive means upward. Target is the most recent pitch request selected strictly before the estimated instant. Motion is interpolated from encoders. Speed spans ±33 ms and requires both endpoints. All entries are medians over available starts. The estimates do not establish real contact or blade motion.

| Source and low | Seen | Estimate / confirmation, ms | Target / measured, mm | Speed, mm/s | Speeds available |
|---|---:|---:|---:|---:|---:|
| Desk 65 first | 8/8 | 74 / 167 | +19.41 / +2.05 | +71 | 7 |
| CL1420 first | 31/32 | 58 / 167 | −17.80 / −1.06 | −79 | 22 |
| Desk 65 second | 8/8 | 290 / 383 | +28.18 / +21.00 | −17 | 8 |
| CL1420 second | 25/32 | 310 / 400 | +5.02 / +3.14 | +149 | 25 |

- The first ≥1 mm movement sustained across two readings in the requested direction began at median 67 ms for both histories. It could be confirmed at 100 ms. First verified Desk writes completed about 10.5 ms after the activation read. Using completed exchanges reduces the median first-low request to +16.84 mm and preserves the direction.
- At 20 / 40 / 60 ms assumed camera age, median second-low speed was −9 / −17 / −6 mm/s on Desk and +97 / +149 / +163 in simulation. At 40 ms just one of eight Desk estimates exceeded 50 mm/s, including neither 51 nor 52. Missing speed windows are excluded.
- **Independent simulator grade.** The simulator recorded 32 first contacts at median 41 ms. Its paddle speed was negative on 27 and never exceeded +50 mm/s. Of 26 second contacts at median 307 ms, 25 had positive speed and 24 exceeded +50 mm/s. Median contact speeds were −10 and +181 mm/s. Median absolute optical timing errors were 10.6 and 9.7 ms where comparable. The three-joint speed estimate can differ substantially from instantaneous speed at the contact point. No physical score follows from this comparison.

## Sign, units and matched inputs

[Reactive 8](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_stroke8.py) uses local radians and distributes the initial negative change across all three pitch joints, favoring the elbow. The [real export](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/joint_report.py) uses degrees from separate starting references for targets and measurements. [CL1420's issued values](../../scripts/continual/execution_memory.cjs) are degrees, with 360/4096 degrees per count. The [simulated actuator](../../scripts/continual/delayed_contacts.cjs) adds the resulting angular displacement to Ready after conversion to radians. Subtract the initial held command and first encoder reading separately. The largest first pitch step was about 13 counts on Desk (10–17) and seven on every simulated start.

The [Ready tangent](../../scripts/continual/opening_replay.py) is −4.936, −5.403 and −4.154 mm/degree on shoulder, elbow and wrist flex. Against the five-joint modeled vertical changes in all 205 Desk readings its median absolute discrepancy was .60 mm for commands and .30 mm for encoders. Neither model measures flex.

Hold each history's actual first six requests fixed. Apply a common linear response from the frozen table model or the same model after Desk 41–50. Compare projected travel at the sixth following measurement, about 200 ms. Parentheses give median absolute error in mm.

| Command source | Measured | Table response | Earlier Desk response |
|---|---:|---:|---:|
| Desk 51–58 | +21.83 | +25.34 (3.79) | +20.57 (2.35) |
| CL1420 | −14.17 | −15.07 (2.97) | −11.78 (2.47) |

The same earlier Desk fit recovered the measured direction on all 40 prefixes. This extends [CL1324](../cl1324_lift_window/README.md) to the latest player. Differences in task timing and issued movements suffice to explain the gross direction. Actual response under unfamiliar requests, other axes, compliance and safe recovery remain unverified. Preserve both controllers.

Reproduce with the pinned public Git object available locally. Recorded replay CPU .36 s. Six CL1432 tests passed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.opening_phase_score
.venv/bin/python -m pytest -q tests/test_opening_phase.py
```
