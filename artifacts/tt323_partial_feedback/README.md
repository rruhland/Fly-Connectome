# TT323 · Earlier partial feedback opened one real wide return

The same physical left-wing ball (`8751`) went backward off the stock arm but became a legal return and drew a powered answer after early partial motion. The untouched right-wing ball (`7333`) gained a real contact but did not pay. Both existing paid controls retained their legal return and powered reply. All eight first arrivals matched their old far contact, powered separation and first legal near bounce. This is one new causal result on a previously inspected receipt, not a fresh-cohort result or a rescue by a direct policy acting alone. [Native pair results](results.json) · [Exact ordinary controls](control.json.gz) · [Partial feedback tapes](partial.json.gz)

| Original TT307 opening | Actual issued changes | Max measured-encoder blade displacement from stock | Actual native result |
| --- | ---: | ---: | --- |
| `7333`, right | 28 | 236.1 mm | No touch → low contact without a legal return |
| `8751`, left | 16 | 86.5 mm | Fault → legal return with a legal powered reply |
| `9983`, paid control | 23 | 72.0 mm | Paid and answered in both roles |
| `12055`, paid control | 24 | 36.5 mm | Paid and answered in both roles |

The unchanged ordinary controller originally touched `8751` at (−.417, −1.494, 1.131) m and sent the ball backward at −.842 m/s after leaving the blade. The new actor began at causal camera tick 54, before the observed bounce or first stock search, and changed 16 actual command ticks. At tick 70 it yielded to a newly robust stock controller. The ball touched slightly sooner at (−.411, −1.456, 1.127) m and separated going forward at +2.977 m/s. It landed on the far half at approximately x −.004, y +.503 m. The far paddle hit back and supplied a second legal incoming ball. This was a useful change of the body entering the normal controller, not a completed ideal donor stroke.

## Why partial motion mattered

The first coherent two-photo opportunity occurred at ticks 48, 54, 60 and 52 for the four listed starts, all before the observed bounce and the original first stock search. The ordinary comparator's early full-pose shadow on those exact public packets found no eligible action. On the two paid controls, the best logged branches had **positive** model travel slack (+38 and +79 ms) but poor model echo agreement (7.20 and 5.25 m/s). The actuated stock motion then reached its actual paid contact 679 and 669 ms after the cue. It shifted the encoder-derived blade center by 31 and 42 mm and rotated it 11.8° and 10.5°. It did not make the commanded donor move that the shadow rejected. On `8751`, by contrast, the best initial full-pose branch had −710 ms slack. The partial policy began anyway because useful rate-limited progress does not require completing the model's proposed pose by its deadline. [Opportunity, observed encoder travel and risk estimates](results.json)

The learned component is an attained face normal, patch speed and velocity-change package in the vision-relative frame learned from previous scored-and-answered play. This is **not** a dynamics learner from pixels alone. The actor also uses the existing internal nominal ball-flight model and installed arm kinematics, then uses one damped local Jacobian update without solving a terminal inverse pose. Its signed desired rate and acceleration envelopes come from 8,365 actual moving encoder transitions on the fixed past split. Those statistical envelopes bound desired feedback rather than changing the installed actuator limits. The ordinary per-tick reference and force limits remain the native ones. The first `8751` option estimated 1.03 m/s echo mismatch and left .452 m of local geometric error after its modeled partial motion. Neither estimate is a certificate of native reach or a reward. The intervention was not an aimed full strike with a fixed departure direction. [Fixed physical protocol](protocol.json) · [Effect split and prior mechanics](../tt321_relative_feedback/README.md)

The blade displacement table is based on measured encoder states with stock forward kinematics up to the original contact clock or the fixed optical appointment when there was no original touch. An independent action-only replay of **all eight** physical tapes reproduced the contacts, landings, scores, placements and event tape. It checked 9,988 actual CAD samples with no penetrations and minimum separation at least 15.5 mm. The capped probe is not a measurement of natural rally length. This prototype, which includes the existing optical forecast, added 48–62 ms p95 per active control clock in these runs. It is not a verified real-time deadline controller. [Independent CAD and exact native replay](native-replay.json)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt323_partial_feedback report
python -m scripts.experimental.tt323_partial_feedback witness
python -m pytest -q tests/test_tt323_partial_feedback.py
```
