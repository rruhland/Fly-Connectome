# CL449 · A half-frame of skew changes control

[Plan](PROTOCOL.md) · [Rays](../../scripts/continual/async_views.py) · [Native experiment](../../scripts/continual/async_views_trials.py) · [Recount](../../scripts/continual/transfer_audit.py)

Each setup starts with the same CL448 table experience and a separate public static CL445 tool survey. Use simulated 640 × 480 RGB, a registered outside view and gripper view at 30 Hz, quantized 30 Hz feedback, 60 Hz control and 50 ms delivery from the outside exposure. The gripper captures 16.7 ms later except in the synchronized comparison. Interpolate the camera pose from bracketing encoder samples and interpolate the moving sightline to the other camera's timestamp. Cross rays with positive depth and ≤8 mm separation. The least squares solver handles rank deficiency, but there is no explicit minimum parallax check. A failed pair falls back to outside apparent size. No wrist-only position.

| Method | −2° flights | +4° flights | Paired positions | Peak over 50 ms, °/s |
|---|---:|---:|---|---|
| Bracketing wrist views | 7 | 5 | 67 / 49 | 78.0 / 49.0 |
| Previous wrist view | 2 | 2 | 22 / 22 | 20.7 / 52.5 |
| Outside alone | 10* | 4 | 0 / 0 | 22.4 / 40.3 |
| Synchronized | 5 | 4 | 75 / 42 | 25.8 / 46.6 |

*Still active at the three-second cap. All counts stop at the first unqualified flight. Keep timestamp alignment when pairing. Outside alone remains competitive. The apparently better score with skew than synchronized has only two examples. Peaks above the intended motion rate warrant a separate limit check in [CL458](../cl458_issued_action/README.md). These are regular simulated exposures with fixed latency, known calibration and deterministic reissue. Real camera jitter and wall-clock deadlines remain untested.

For this and linked drop studies use the CL448 environment, with WRIST_PROFILE pointing at the matching local file. Its hash is stored in each record. The profile itself stays private. Run `python -m scripts.continual.native_batch async_views_trials 0 1`. Use `python -m scripts.continual.transfer_audit` to check archived studies CL449, CL451 and CL454–458 without the profile. Primary, 83.02 CPU seconds.
