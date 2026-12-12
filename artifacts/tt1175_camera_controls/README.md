# What changed on the shared camera assembly?

On the same simulated SO-101 with the longer paddle neck and 134° wrist assembly, two stationary cameras earned **32/32** possible returns. The left plus wrist pair earned **23/32**. Both supplied estimates on all 135 matched incoming ticks. The moving view had less precise position and velocity estimates, particularly at the 90th percentile.

| Physical setup | Input | Returns on successive starts | Total | Reached four |
|---|---|---|---:|---:|
| Corrected neck, 57° board | Left plus wrist | 4, 4, 4, 4, 4, 4, 4, 4 | 32/32 | 8/8 |
| Corrected neck, shared 134° board | Left plus wrist | 4, 1, 4, 2, 0, 4, 4, 4 | 23/32 | 5/8 |
| Corrected neck, shared 134° board | Two fixed cameras | 4, 4, 4, 4, 4, 4, 4, 4 | 32/32 | 8/8 |
| Original neck, 57° board | Left plus wrist | 4, 2, 4, 4 | 14/16 | 3/4 |

Each start ends at four paid returns or the first arm fault. **Four is a cutoff.** These data cannot estimate complete streaks. The eight historical [TT1054](../tt1054_wrist_streaks/README.md) assignments in order were 8205, 5167, 14293, 12404, 4830, 13355, 6910 and 13260. The first serve, unplayable feeds and lets earn zero. Partner misses keep the count through the next assigned serve. The [protocol](protocol.json) reserved a single worker for 220 CPU seconds. The trial loop stopped at 211 CPU seconds to allow for report generation. Only the first four original-neck starts finished. The fifth was interrupted and excluded.

## Comparing changes

**Grip.** On the first four starts, the original 57° assembly earned 14/16. Moving the blade 6 mm farther from the jaw earned 16/16 with the same camera, motor prior and frozen calibration. The blade-to-gripper gap at setup changed from −3.42 mm to +2.58 mm. This small comparison gives no indication that correcting the neck alone prevented the arm from returning the ball. The original grip has a known overlap. These setup measurements do not establish full-motion clearance.

**Camera and supports.** The corrected 57° assembly earned the maximum on the full panel. Switching to the shared 134° assembly changed the aperture, angle, field of view, bracket geometry, calibration and moving mass. The smaller board and supports total 34.36 g and the shared assembly weighs 53.23 g. These two setups cannot isolate a single optical parameter.

**View on the same body.** The two stationary cameras earned nine more returns across these capped starts on the corrected shared assembly. The board stayed mounted for both conditions. The stationary observer uses the standard TT546 image crops with full-image reacquisition. Left plus wrist uses simultaneous native RGB. A useful next diagnostic would be to measure how reliably the wider moving view estimates speed immediately after a fast direction change. This control panel uses the simulated TT478 partner and does not establish performance against a person.

## First incoming ball

The [review](../../scripts/experimental/tt1176_camera_review.py) matched the physical events through the first playable delivery for each pair. It compared the first approach before near racket contact, on common control ticks between −1.53 and −0.50 m along the table with longitudinal speed below −1.1 m/s. It required identical true position and velocity on every compared tick. Ground truth was logged separately after each command. The player received the optical estimates, encoders, reference and public outcomes.

| Setup | Estimates | Median position error | 90th percentile position error | Median velocity error | 90th percentile velocity error |
|---|---:|---:|---:|---:|---:|
| Corrected 57°, left plus wrist | 133/135 | 1.25 mm | 4.45 mm | 0.034 m/s | 0.229 m/s |
| Corrected 134°, left plus wrist | 135/135 | 6.92 mm | 52.70 mm | 0.125 m/s | 1.398 m/s |
| Corrected 134°, both stationary | 135/135 | 1.19 mm | 3.98 mm | 0.026 m/s | 0.214 m/s |

Errors use each stream's available estimates. On the 133 shared estimates for the two moving views, the 134° median position error was 6.78 mm. Estimates can include propagated tracks, so availability alone does not imply a usable ball detection on every frame. The 135 ticks come from only eight approaches.

## Check the records

The [runner](../../scripts/experimental/tt1175_camera_controls.py) started each condition from the [TT937 motor checkpoint](../tt937_public_player/before_confirmation.json). Each motor carried its own learning in order and received no updates after the cutoff. All wrist orientations were frozen, with [TT1051](../tt1051_wrist_course/calibration.json) for 57° and [TT1110](../tt1110_common_body/long.json) for 134°. The earlier full-length TT1054 result adapted the angle and carried post-cutoff experience. Its first four historical returns per game are retained separately in the [summary](summary.json).

The review checks assignment identities, public award times, termination reasons, command bounds, motor memory continuity and hardware records. It does not run a separate physics replay. From the repository root, reproduce the report and check its source hashes with the saved tapes.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:src MUJOCO_GL=egl LP_NUM_THREADS=1
.venv/bin/python -m scripts.experimental.tt1176_camera_review
.venv/bin/python -m pytest -q tests/test_tt1175_camera_controls.py
```
