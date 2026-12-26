# CL1590 · Similar visible flights still hide opposite paddle movements

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/matched_opening.py) · [Paired rows](results.json.gz) · [Tests](../../tests/test_matched_opening.py)

**No visually matched release also reproduced the recorded paddle lift.** [CL1323](../cl1323_desk_motion/README.md) found four of eight Desk activations with a matching CL1321 flight and none with encoder travel within 5 mm at 200 ms. [CL1546](../cl1546_desk_span/README.md) raised the optical count to six on even exposures and five on host stamps. The arm still moved in opposite directions. None of the visual links on [CL1570](../cl1570_settle_credit/README.md) passed the motion comparison either.

Use the [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) pitch tangent. All values below are median mm from activation, positive upward. Compare the latest target selected strictly before each deadline with interpolated encoder motion. The first column after the count is the initial target. Two clocks share the same 16 launches. Three mixed offers never activated.

| History | Activated | Initial | Requested / measured at 100 ms | Requested / measured at 200 ms |
|---|---:|---:|---:|---:|
| Desk 65 | 8 / 8 | +12.8 | +22.8 / +6.3 | +28.3 / +21.8 |
| CL1546 even | 16 / 16 | −8.9 | −24.4 / −5.6 | −2.0 / −17.8 |
| CL1546 locked | 16 / 16 | −8.9 | −24.5 / −5.6 | −2.8 / −17.4 |
| CL1570 base | 21 / 24 | −8.9 | −22.0 / −5.5 | +2.6 / −15.9 |

Match the time between first and second visible lows within 32 ms and apparent rise and lateral drift within one held ball radius apiece. On even exposure 13 simulated attempts had two readable lows. Six attempts matched six Desk activations over ten links. Locked had 12 readable, four matched five over seven links. On mixed 18 were readable and two matched two. Among those linked with [CL1586](../cl1586_moving_low/README.md) estimates, the mean signed errors were +16 ms on six Desk activations vs −45 on five even releases, +18 on five Desk vs −47 on three locked, and −8 vs −62 on two each for mixed. Count each trajectory once per comparison. Differential timing error remains after this visual selection. The comparison cannot identify its cause.

## Could the current motor produce a closer opening?

Exact R8 playback would exceed current limits. The largest first pitch step on each recording was 10–17 counts, vs seven allowed initially and eight later. [CL1324](../cl1324_lift_window/README.md) already showed that the actual R8 commands can produce similar 200 ms lift in a simulated response. Here the [CL1432](../cl1432_opening_phase/README.md) table and earlier Desk 41–50 response models reproduce its archived position projections exactly. The latter's median absolute error at 200 ms was 2.34 mm on R8, 1.48 on even, 1.66 locked and 1.66 mixed using each player's actual six commands.

At activation use the practiced motor and initial body estimate for six exchanges without new observations. Compare giving it the predicted time until the following encounter, the current approach, or the current approach through its due read then switching back. Keep all position, step, acceleration and braking limits. The original horizon reproduced all 53 actual first pitch commands. Both changed horizons reversed every opening sign. These are six-step projections with the observed starting references, without new flight feedback.

| Panel | Following | Approach | Switch back | Rapid turns in first six, same order |
|---|---:|---:|---:|---:|
| Even | −19.5 / −16.8 | +9.6 / +7.4 | +7.8 / +5.8 | 48 / 70 / 70 |
| Locked | −20.4 / −16.1 | +10.1 / +7.3 | +8.3 / +5.9 | 48 / 72 / 74 |
| Mixed | −16.0 / −14.7 | +11.1 / +8.0 | +10.0 / +8.0 | 63 / 80 / 82 |

Cells give projected median mm at 200 ms using table / earlier Desk response. Rapid turns count opposite nonzero pitch increments on one axis within three exchanges, pooled across the three axes. Only the approach horizon brought both projections within 5 mm on any of the visual links. It reached one of six Desk activations even, two of five locked and one of two mixed. All were small lifts on 54 or 58. Both filmed lifts on 51 and 52 were missed. This misses the screen for an active contrast. The archived visual trajectories would themselves change under new actions. No strike, real response or safety claims.

## Verification

From the project root with NumPy and the pinned Desk object, run the commands below. Use `--record` only with results absent. An early implementation projected the sixth velocity increment instead of cumulative position. It failed the CL1432 magnitude comparison. The corrected convolution reproduces both sets of eight Desk projections exactly, with an independent test summing increments. CPU seconds were 1.02 for the discarded run, .95 for the corrected replay, .88 for exact verification and 1.28 for four tests.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 3 .venv/bin/python -m scripts.continual.matched_opening
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_matched_opening.py
```
