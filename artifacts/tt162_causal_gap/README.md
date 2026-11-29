# Learn which early joint changes actually move the blade toward the ball

TT156's warning found eight future misses in time to change the real controls, but none of the borrowed strokes rescued one. TT162 tests a different mechanism. A failed trajectory becomes a local motor-response experiment. The useful label is the achieved, precontact change in ball-to-blade geometry, not a nominally legal stroke, final point reward, or a previously successful motor tape. [TT156 real action comparison](../tt156_risk_action/README.md)

## Identify short force-limited responses on the real simulation

The six training and six release-disjoint held cases are genuine terminal wing or midline-adjacent misses from a standard continuous TT111 run. The filing rule uses observed-native geometry separately from the actor. The ball projected to the deep receiving line is 0.965–1.105 m high and 95–320 mm off center. Both sides and both touched and untouched misses are assigned. The fixed original centered SO-101, motion bounds, referee, and continuously drawn reactive opponent are retained. [Registered sources and cases](protocol.json)

At the first valid rising inbound estimate between y = −0.63 and −0.93 m, the practice harness saves the exact attained physical state and ordinary public stereo history. The same paced joint reference trajectory supplies a control in each practice fork. Four axes are independently disturbed by ±0.14 rad at the reference, under the original slew, actuator and table guards. The sample horizon is chosen from currently observed optical depth and speed, then fixed before any fork. It is not selected from the eventual contact time. The difference at that common horizon is evaluated only if neither branch has yet reached the ball. The blade estimate comes from ordinary encoders and the known rigid geometry. The ball is estimated from the corresponding causal RGB, on the originally unmarked ball.

The small local identified map estimates final achieved joint change per applied reference increment. It learns from opposite real interventions, not correlations between bad outcomes or static kinematics. Five development releases supplied all eight bounded probe paths. One lacked the required early optical cue and remained absent. Across the twenty actual opposite pairs, the median blade-center difference was **58.9 mm** and all twenty observed optical gap contrasts had the expected sign relative to the measured paddle displacement. That last check is mainly a physical and sensory consistency check on the shared incoming ball. It is not evidence that the method can predict a new ball or score. A separate leave-one-release-out motor map predicted achieved joint-displacement direction with median cosine .999. Drive magnitudes varied substantially. The requested wrist-reference change produced between .37 and 1.27 times its nominal amplitude in achieved wrist angle across these states. [Native probes](practice.json.gz) · [Release-blocked signed response audit](identified-response.json)

## Use it once, without copying an earlier movement

The actual held actor retains the ongoing ordinary policy and its optical input. At the equivalent public cue it predicts where the existing body-only dynamics will take the blade from the current measured encoders, issued references, and the current stock plan or target. It proposes a bounded additive joint offset from the measured response map to reduce the predicted distance to the flat face over a short optical flight window. It checks small image-position variations and rejects large changes in face orientation. No alternative is required to score in a nominal ball or contact simulation. Once a correction is chosen, it rides on the **live** ordinary desired references for a short lease, rather than using future archived actions. The evaluation knows which offer to watch from the number of past actual own returns. It does not send an old contact time, future ball state, or opponent draw to the actor. The old TT111 motor bank is reconstructed per point and must match its authentic digest. Stock must replay its old full physical course exactly before any change is credited. [Held controller](../../scripts/experimental/tt162_gap_policy.py)

## Six held physical comparisons

| Release | Stock contact | Changed first command | Alternative contact | New legal return |
| --- | --- | --- | --- | --- |
| 5544 | No | None | No | No |
| 8999 | No | Tick 68 | **Yes** | No |
| 11807 | No | Tick 258 | No | No |
| 13997 | No | None | No | No |
| 3779 | Yes | None | Yes | No |
| 11464 | Yes | None | Yes | No |

All six ordinary arms reproduced their exact archived full games. In the changed branches the physical prefix, actual far impact, near bounce, and random target matched before the correction. The system reached the blade on one genuine held ball that stock never touched. It was a 74.68 mm rim contact, approximately 56.70 mm below the face center and 240 ms after the first altered command. The ball still left the blade nearward at −2.91 m/s in y, so this was an acquired touch, not a legal return. At the planned near clock the public ball-to-blade center gap shrank from 110.0 to 106.1 mm. Both actual 8999 tapes replayed exactly, with zero penetrations in 1,630 original CAD solver samples. [All physical forks](held-physical.json.gz) · [Paired optical and return outcomes](physical-summary.json) · [Literal first touch](first-touch-tapes.json.gz) · [Independent replay](independent-replay.json)

A fixed unit-gain kinematic assumption had .400 rad/rad mean out-of-release response error. Mean measured response per axis reduced it to .194 and the local map to .189. Most of the identification gain therefore came from measuring actual actuator response rather than from fine state-specific tuning. The estimate found one real improving contact path, but its broad-face authority and legal payoff remain unproven. The unchanged gate did not advance to whole games.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt162_causal_gap practice
python -m scripts.experimental.tt162_causal_gap figure
python -m scripts.experimental.tt162_gap_policy
python -m scripts.experimental.tt162_gap_report
python -m scripts.experimental.tt162_gap_report --replay
python -m pytest -q tests/test_tt162_causal_gap.py
```
