# More torque changes the swing, not the received ball

The centered stock SO-101 really is torque-limited during ordinary low-center attempts. Its wrist-flex actuator was driving against its speed-dependent torque cap on **every solver substep in the final 120 ms** of each of six missed rim contacts. Shoulder pan was capped while driving on a median 80% of that interval. Yet raising the five positioning actuators' stall authority by 25% **lost three of those six touches** when issuing the identical controls. None of the ten measured low-center balls landed legally at either authority. Torque headroom is real, but a stronger copy of the existing movement is not a viable receiving lesson.

## Physical matched control

The original 192-game centered course had 49 projected low-center offers without an ordinary return when lateral position and height were projected to the same y = −1.53 m plane. The frozen screen uses all six touched offers, four deeper untouched cases selected by preset lateral and height bands, and one paid low wing and one paid ordinary center. Native interpolation on the unchanged stock tape confirms the ten low-center balls were all inside ±100 mm and below 1.00 m at that actual plane. Their heights were 0.953–0.993 m. They are different naturally drawn launches/receives, not adjustments to one donor ball. [Frozen roster and source checksum](mechanism.protocol.json) · [Exact archived controls, launches and events](source-tapes.json.gz)

Both arms replay the same original controls from launch, and all 12 stock tapes reproduce their original physical events. The assisted branch changes only the five near positioning motor caps beginning on the first control boundary after the far racket separates. The stock ±3.35 N·m stall caps become ±4.1875 N·m while the same directional motor envelope still sets the available torque according to current rate. The gripper is unchanged. There is no change to the fixture, ball, opponent, geometry, link mass or inertia, servo gains, reference slew, joint limits, camera placement or the 5.454 rad/s nominal no-load speed. Assistance ends on the first near racket separation or at the predeclared bounded expiry. All 12 target far contacts and near table bounces remain exact. All 11,313 solver substeps in the two changed or corresponding control suffixes are checked for CAD penetration. There were none. Earlier identical replay prefixes were verified by their original event tapes. [Physical receipts and actuator traces](mechanism.json.gz)

| Paired physical results | Stock | +25% torque, same commands |
| --- | ---: | ---: |
| Low centers touched | 6/10 | 3/10 |
| Low centers with ≤58 mm radius and face alignment ≥.75 | 0/10 | 0/10 |
| Low centers legally returned | 0/10 | 0/10 |
| Paid wing and routine controls, legally returned and answered | 2/2 | 2/2 |

At the stock impact clock or the direct inbound plane for no-touch cases, the low-center blade centers differed by **7.3–26.5 mm**, with a median of 18.1 mm. The six stock rim radii were 75.4–76.0 mm. Among the three touches still present under aid, the smallest was 72.9 mm. On 6989 the ball separated with less downward velocity, from −1.410 to −0.678 m/s, but its forward speed worsened, from −3.115 to −3.450 m/s. The motion axes did not approach 90% of nominal no-load speed in the final 120 ms of the stock rim contacts. The recorded torque comes from the solver that just ran, and the cap uses the sign of that torque and the velocity *before* the same substep. Measuring requested control alone would not establish saturation.

The full physical comparison took 41.31 CPU seconds. One earlier invocation rechecked an identical long pre-fork rally in full-CAD mode and was stopped before it wrote any row, at about 23 CPU seconds. The frozen sample and treatment did not change. It is excluded from the tabulated physical comparison and yielded no result.

## Can a matched motion search use the authority?

TT72 and TT127 used changed Cartesian geometry or mount placement, and TT145 changed when planned motions could start. This comparison instead holds the original stock support, camera, and ball fixed, and asks if a new joint path can make productive use of the measured actuator bottleneck. Four predeclared natural lows cover both lateral edges and the central interior, including a deeper original no-touch. The same already-attempted position/normal seeds and candidate budget are available on both plants. Each branch gets 144 compiled candidate rollouts with common initial perturbations, using feedback on face access and desired outgoing impulse to choose the later proposals. If either predicts a contact within the face interior or legal score, it buys three distinct physical finalists each. Candidate predictions can use the exactly replayed state as a development teacher. These are never features in a live policy. [Frozen acquisition and promotion gate](attainment.protocol.json)

| Natural release, measured x / z at y = −1.53 m | Forecast inboard contacts, stock / assisted | Closest actually issued contact radius, stock / assisted | Legal native replies, stock / assisted |
| --- | ---: | ---: | ---: |
| 6989, −82 mm / .988 m | 14 / 13 | 61.5 / 61.6 mm | 0/3 / 0/3 |
| 10842, +88 mm / .993 m | 9 / 7 | 59.5 / 74.9 mm | 0/3 / 0/3 |
| 14183, +40 mm / .983 m | 7 / 18 | 62.1 / 66.5 mm | 0/3 / 0/3 |
| 6003, −19 mm / .956 m | No seed at either authority | No new stroke issued | Not tested |

These are counts over 432 candidate rollouts per setting, including retained seeds, not counts of independent incoming balls. There was **no modeled legal shot on either plant**. The 18 native finalists were ranked for the entire impulse, not simply by smallest radius. They all touched and none scored. The listed forecasts include closer but inferior-impulse model options that were not physically issued. The predicted and achieved contact radii of the actual finalists agreed to within 7.1×10⁻¹⁴ m when started from the same reached native state. This does not certify the model under sensor error, but it does exclude a large prediction error in those particular face contacts. All exact far impacts and near bounces held, and none of the 13,181 new native suffix solver samples showed CAD penetration. The comparison used 33.73 CPU seconds. [Native teacher and issued actions](attainment.json.gz)

This closes the promotion gate, which required at least two release-distinct assisted-only interior scores with real TT37 answers. No assistance plateau was trained, nothing was transferred to the original body, and no full-game score is claimed. Saturation alone is a poor signal for a transferable lesson. More torque made some trajectories reach inner face locations in the model but did not make these motion families produce a lawful outgoing impulse. The deepest untouched ball also had no admissible seed under the common geometry generator. That is a limit of this teacher family, not a global reachability or physical impossibility proof. A future original-arm test would be better justified by a different early motion family or demonstrably better forecast timing, not by sweeping the torque multiplier. The nearby TT145 sensor-only result measured a one-frame-refresh change from a 4.08 m/s velocity error to 0.097 m/s at the same later clock on one actual incoming offer, but did not yet turn that correction into a new stock return. [Fresh reobservation measurement](../tt145_two_clock/early-errors.json)

## Replay

The compact tape pack avoids needing the untrimmed 192-game archive to check the final physical evidence. The two acquisition scripts can regenerate the same full docket and proposals when that SHA-pinned archive is present.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt154_replay_published mechanism
python -m scripts.experimental.tt154_replay_published attainment
python -m pytest -q tests/test_tt154_actuator_curriculum.py
```
