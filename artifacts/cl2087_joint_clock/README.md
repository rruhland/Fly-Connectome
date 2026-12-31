# CL2087 · Carry actual simulated arm motion into a drop

**The posture memory won four pairs on one response but gave up seven openings.** A simulated acknowledgement 11 ms later cost five of those 12 pairs. Changing to a model in which the lens follows a tilting mount left two pairs. Prefer an unshifted first attempt and investigate compensation from measured movement. No version consistently clears the original neutral posture across the different responses.

### Same eight historical desk interpretations

Counts are openings / pairs / triples. As in [CL2073](../cl2073_ready_stance/README.md), every counted contact must move the face up faster than .05 m/s and reach a simultaneous 45 mm rise and clearance. Start scoring on the second physical contact. Count all 64 offers per arm, including waits. Each learner carries the ordered history within one installation. All controls retain the older motor updates.

| Simulated response | Learn posture | Freeze posture | First lesson only | Original neutral |
|---|---:|---:|---:|---:|
| Signed response | 31 / 9 / 5 | 31 / 6 / 1 | 31 / 8 / 3 | 36 / 7 / 0 |
| Velocity retained | 35 / 12 / 4 | 42 / 8 / 2 | 38 / 7 / 3 | 42 / 11 / 3 |
| Same with longer delay | 35 / 7 / 3 | 40 / 6 / 0 | 36 / 7 / 1 | 42 / 7 / 2 |
| Velocity retained and shared pitch | 34 / 2 / 0 | 40 / 1 / 0 | 35 / 1 / 0 | 39 / 1 / 0 |

**Separating mechanics from adaptation.** Repeating the *same* older learned commands through original expiry gave 31 / 9 / 5 on the signed arm, 34 / 13 / 5 on both shorter and longer delay, 33 / 5 / 0 with shared pitch. The 12 to seven pair decline in responsive play with the extra delay did not appear in that fixed-tape comparison. It includes changed vision, commands, learning history and expiration. Holding the 45 mm rule fixed, neutral with longer delay reached four once. No online posture reached four. Signed response at neutral differed in six of 64 command histories from CL2073, without changing any award. Simulated receipt time here matches the 7.5 ms assumed by the earlier actuator, instead of returning a synthetic 15 ms acknowledgement.

**Motion.** The average absolute difference between requested and achieved initial elbow and wrist displacement on nonzero postures was .13 counts on the signed arm vs 3.70 on the alternative. One simulated wrist was seven counts from target. Despite 1.2 s of preparation hold there was up to .27 mm of residual center height range over the last 12 reads. In the velocity-retaining model, learning posture reduced measured held travel from 7.74 to 5.10 counts and rapid turns from 4.75 to 4.04/s. Measured jerk per speed increased from 484 to 486. The separate fixed-tape comparison keeps the same opening commands. The simulator omits any active response to a supporting hand.

### What was implemented

Use [the pitch integration](../cl2079_wrist_clock/README.md) after acknowledgement, 7.602 ms from sampled feedback. Test 18.37 ms as a separate stress including a read-duration penalty. Integrate at 1 ms internal boundaries, with fractional observations at all 22 native field samples per tick. The signed comparison retains its own dynamics, timing and interpolation. Keep the original world fixed during the same [slow simulated preparation](../../scripts/continual/ready_stance73_play.py) before each offer. Keep the ball stationary at its release location during preparation. Keep arm position, velocity, memory of prior target changes and grip dynamics across the release. Only the physical clock for the new ball is reset. Measure the actual quantized joints and actual reference separately. A [shared tilting mount](../cl2084_blade_clock/README.md) replaces earlier flex entirely and gives the lens the resulting gripper pose.

[Python](../../scripts/continual/joint_clock87.py) builds an in-memory variant of the earlier field with [actuation](../../scripts/continual/joint_clock87.hpp) integrated before contact. [Paired rollout](../../scripts/continual/joint_clock87_panel.py) · [Audit](../../scripts/continual/joint_clock87_score.py). The full command tape including preparation was checked against the dense stepwise simulation, and 61,440 public actions reissued. In tests, neutral signed motion and all six new blade alternatives reproduce the corresponding older field and measured-motion replays. The 1 ms clock matches the standalone actuator even across preparation.

These are projected cameras with the earlier nearest wrist pairing, synthetic acknowledgement and hold and a still presentation during optical warmup. Each offer starts at Ready, with no second inter-offer recovery trial. The simulation assumes preparation with external clearance. No real safety, physical bounce, or comparison against a live launcher.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/joint_clock87.py) · [Tests](../../tests/test_joint_clock87.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.joint_clock87_panel signed coupled delayed shared
taskset -c 0 .venv/bin/python -m scripts.continual.joint_clock87_score
.venv/bin/python -m pytest -q tests/test_joint_clock87.py
```
