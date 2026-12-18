# CL590 · Hold the face steadier across uncertain impact times

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/face_rotation.py) · [Verifier](../../scripts/continual/face_rotation_score.py) · [Evidence](results.json) · [Tests](../../tests/test_gravity_axis.py)

The independent movement_basis agent proposed suppressing face rotation around the predicted encounter. Use the optically fitted Jacobian to penalize normal change while regularizing translation and movement size. Redistribute the intended change in pre-contact reference over the preceding eight commands. Saturation and actuator dynamics can still move the actual contact. Compare nominal and four shifted heights using the same rate tape. All launches are separate from CL586.

| Rate change | Nominal legal | All five legal | Nominal saves / losses | Median change in angular rate at shared contacts |
|---|---:|---:|---:|---:|
| None | 69 | 62 | 0 / 0 | 0 |
| Half | 51 | 36 | 3 / 21 | −1.09 rad/s |
| Full | 39 | 23 | 4 / 34 | −1.69 rad/s |
| Amplify | 62 | 47 | 1 / 8 | +.42 rad/s |

Full suppression reduced actual face rotation in 74/85 common nominal contacts. Compute the magnitude of angular velocity crossed with the face normal in the evaluator. Only 12352 went from a nominal loss to a five-height win under either suppression. The required count was three. Stop before fitting a selector or replaying the development rosters. The result rejects this joint transformation. It does not identify an optimal impact rotation.

Use CL524 settings and run `python -m scripts.continual.native_batch face_rotation 0 1 2 3` first. Run `python -m scripts.continual.face_rotation_score`. Primary implemented and verified this study. Reported CPU seconds were 88.45.
