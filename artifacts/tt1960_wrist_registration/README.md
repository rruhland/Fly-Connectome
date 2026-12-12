# TT1960 · Register the wrist camera from a removable table target

A wrist camera and encoders recovered the mounting angle to **0.588°** on the corrected 134° assembly. The resulting wrist-only player matched the archived stereo-calibrated player's consecutive flight counts on all three TT1900 releases, with **13, 12 and 13 verified flights** at the 4.5-second cutoff. The same player with a rough camera angle lost the ball after one flight on every release. [TT1900 comparisons](../tt1900_wrist_priors/README.md) · [TT1960 results](summary.json)

| TT1900 release | Wrist target | TT1110 stereo fit | Rough angle | Wrist first rise | Stereo first rise |
|---|---:|---:|---:|---:|---:|
| G | 13 capped | 13 capped | 1 drop | 147.53 mm | 145.05 mm |
| H | 12 capped | 12 capped | 1 drop | 155.21 mm | 146.55 mm |
| I | 13 capped | 13 capped | 1 drop | 116.06 mm | 150.97 mm |

Mean absolute first-rise error from 120 mm was 22.23 mm with the wrist fit and 27.53 mm with stereo. The individual rises vary in both directions. All three wrist trials lasted 270 controls, so the matched counts are censored. The simulator reissued the native commands on a fresh world and checked all 38 flight awards and minimum blade-to-gripper clearance of 2.53 mm. The public packet test reproduced all 810 commands from wrist detections, encoders and references. [Replayable evidence](summary.json) · [Test](../../tests/test_tt1960_wrist_registration.py)

## Camera setup

Eight hue-coded 50 mm spheres on removable pegs give known target locations in the table coordinate frame. The simulator renders the spheres in ordinary wrist RGB. The arm takes a brief command sweep at the table and records seven synchronized 384×288 wrist frames and encoder readings. Hue and connected-component shape identify spots. The calibration aligns their image rays with surveyed target rays in the nominal moving camera's coordinates, solving one proper rotation by singular value decomposition. Four frames provided 16 detections from four distinct targets. The later three frames supplied 13 detections with 1.19 px held-out reprojection RMS. The evaluator measured mounting-angle errors of 0.588° for the wrist fit, 0.035° for the stereo fit and 18.522° for the rough installer angle. The solver uses the known aperture, intrinsics and surveyed encoder chain from TT1900 and estimates orientation alone. [Wrist exposure](setup.png) · [Captured packets](wrist.npz) · [Survey](survey.json) · [Calibration](calibration.json)

The target is present for the table setup and absent in every scored drop. The wrist solver receives target coordinates, RGB and encoders. The simulator's installed angle only grades the fit afterward. During drops the camera estimate stays frozen, each actor starts with zero prior bounce trials, and every release uses the existing TT1840 within-bout tilt correction from TT1900. [Runner](../../scripts/experimental/tt1960_wrist_registration.py) · [TT1840](../tt1840_optical_drift/README.md)

## Remaining dependencies

| Deployment prior | Evidence |
|---|---|
| Camera rotation | TT1900's rough angle failed on all three releases even with the fitted body and rebound. The wrist target replaces the TT1110 two-camera orientation fit on these matched releases. The aperture position, lens intrinsics and encoder-chain geometry still come from a survey. [TT1110](../tt1110_common_body/README.md) |
| Paddle geometry and command lag | TT1960 uses the TT1065 paddle model fitted to external optical paddle-marker poses and the TT653 encoder-based response with estimated 48 ms lag. TT1900's rough 25 cm arm and zero lag reached the cutoff on G and I and dropped after seven flights on H. Those two estimates were removed together, so their individual contributions remain unresolved. [TT1065](../tt1065_rotary_transfer/summary.json) · [TT653](../tt653_body_feedback/README.md) |
| Effective rebound | TT1960 keeps the 0.821864 incoming/outgoing TT1711 table displacement estimate from paired cameras. The TT1900 value of 0.5 produced 9, 6 and 9 flights with the fitted camera and body, lasting to the cutoff on G and I. TT1902's 0.8 rounded from the table estimate sustained all three with the original fitted camera and body. With the rough body and 0.8, two reached the cutoff and H stopped after four. A rough rebound around 0.8 is a candidate for a wrist-only acquisition test with a prospectively chosen value. [TT1711](../tt1711_separate_flights/README.md) · [TT1902](../tt1902_round_rebound/README.md) |

This is a simulated orientation calibration on one target layout and one camera assembly, with an inspected design and three reused release seeds. The held frames come from the same brief sweep. A setup without the removable targets, all-wrist acquisition of the paddle model and rebound, and physical-arm precision remain untested.

## Reproduce

From the repository root, with CPU slot 3 available

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 LP_NUM_THREADS=1
taskset -c 3 .venv/bin/python -c 'import runpy,sys; sys.setrecursionlimit(5000); runpy.run_module("scripts.experimental.tt1960_wrist_registration",run_name="__main__")'
taskset -c 3 .venv/bin/python -m pytest -q tests/test_tt1960_wrist_registration.py
```
