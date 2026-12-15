# CL057 · Can a measured miss guide a whole stroke?

[Protocol](PROTOCOL.md) · [Reissue](../../scripts/continual/motion_capture.py) · [Practice](../../scripts/continual/motion_response.py) · [Scoring](../../scripts/continual/motion_score.py) · [Summary](results.json) · [Movements and departures](movement.npz) · [Tests](../../tests/test_motion_response.py)

**No legal returns. Stop local linear inversion.** On the six CL056 passes, 180 paired single-coordinate practice motions earned zero. The learned edit touched two balls, one of five higher arrivals and the sole lower one. Both continued toward the arm after separation. The high departure was (+0.04, −1.61, +3.21) m/s and the low departure was (+0.24, −2.58, −2.34) m/s. Neither produced an opponent-side landing. The ±1 mm checks apply only to legal returns, so none ran. The requirement was two new higher returns surviving both changes.

The evaluator saved each of the 21 CL048 earned pre-stroke states and reproduced all 12 contact and nine award labels. Only the evaluator uses these states. In practice each accepted miss supplies a camera-derived target at a fixed time, 13 to 28 controls after onset. Each motion perturbs three successive five-joint reference positions. Compare fitting the response from achieved movement using encoders and the earlier body map, from desired joint references, or from achieved movement given the opposite lesson. All paired response observations were available. The common measurement time preceded closest approach across the four compared motions.

| Five higher misses | Predicted residual mm | Measured residual mm | Progress along target mm | Change in blade angle | Change in forward speed m/s | Center distance mm |
|---|---:|---:|---:|---:|---:|---:|
| Original | 184 | 184 | 0 | 0° | 0 | 135 |
| Encoder inverse | 41 | 153 | 38 | 12.4° | −0.04 | 117 |
| Reference inverse | 107 | 204 | 22 | 11.8° | −0.09 | 182 |
| Opposite lesson | 321 | 406 | −211 | 20.3° | −0.89 | 245 |

Medians. Predicted residual uses the empirical response for all edits. The first five metrics compare at the common tick within each shot. Center distance uses the native evaluator's own closest approach or contact. The learned motion reduced that distance in three of five cases and raised the blade in only two. The probe fit substantially overstated the achievable correction when many joint changes were combined. These reused inputs do not test continual learning. Check whether the body can produce a useful **forward** hit in a different interception window before asking an online rule to converge to it.

State capture cost 43.29 CPU seconds. Each evaluation used 21 original checks, 180 practice trials and 24 comparisons. The first took 12.97 CPU seconds. Repeating with departure and landing saved took 12.76 and reproduced the other arrays. The following commands rescore archived data. Recapturing or repeating practice overwrites timing metadata, so regenerate dependent results in order.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional reissue and practice
# .venv/bin/python -m scripts.continual.motion_capture
# .venv/bin/python -m scripts.continual.motion_response
.venv/bin/python -m scripts.continual.motion_score
.venv/bin/python -m pytest -q tests/test_motion_response.py
```
