# CL581 · Unchanged images can pass the time checks

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/static_scene.py) · [Verifier](../../scripts/continual/static_scene_score.py) · [Evidence](results.json) · [Tests](../../tests/test_effect_resolution.py)

**Fresh timestamps did not establish a moving ball.** Repeat the first CL466 camera pair at a fixed registered pose, with one second of advancing timestamps and initial encoders. We verified both original local image sequences against their full capture digests. For comparison, use the first second of each original recording. Use CL562 online with zero surveyed roll, a 25 ms image delivery assumption and modeled processing, motor and bus delays. The repeated outside and wrist images in a pair were originally exposed one tick apart. They need not describe a perfectly stationary 3D point. This tests frozen digital content.

| Offline first second | Original camera sequence | Frozen images | First proposal on frozen | After duplicate preflight |
|---|---:|---:|---:|---:|
| Center | 15 | 23 | Tick 10 | 0 |
| Changed | 15 | 18 | Tick 10 | 0 |

Each repeated stream yielded 27 packets. All 29 repeated pairs per case were detectable. Neither changing recording had any adjacent exact duplicates across 118 and 95 pairs. The study withheld all suspect packets and verified no movement proposals through the no-track stop. The [new entry point](../../scripts/continual/checked_rehearsal.py) rejects the entire recording before loading controls if either camera repeats. Tests cover the early rejection and preservation of timing errors. The check runs offline on an immutable recording. It does not protect a running device.

The diagnostic compares consecutive RGB bytes per camera. An unchanged real view can legitimately repeat, and new noise or compression can defeat the check. A held ball, background distractor or repeated image with a single changed pixel could still cause a request. Require independent exposure evidence, separate release detection and physical safety validation before any powered use. Keep calibration and recordings private. The historical controller and the CL569 mask have different startup behavior. Do not treat the latter as a safety interlock.

Use the [recording format](../cl495_guarded_read/README.md). Run `python -m scripts.continual.static_scene /private/recording` for the content check alone. For the complete file-only exercise use the [physical protocol](../so101_first_drop/REAL_TRIAL.md). Reproduce this study with `python -m scripts.continual.static_scene_score /private/center /private/changed` using complete CL466 captures including any tail frame. Primary, 3.57 CPU seconds.

A separate end-to-end command check used both complete simulated records with CL526 encoder timing, 25 ms assumed camera transport, zero survey roll and 2 ms bus allowance. Online on center entered rehearsal and reported expiry after 44 nonzero requests. Frozen on changed completed with 19. Measured times are load dependent. Repeating the first pair at the second timestamp in each recording blocked both before rehearsal. These are hypothetical decisions against fixed feedback.
