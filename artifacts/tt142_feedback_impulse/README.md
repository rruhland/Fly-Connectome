# Two paid corrections did not support a shared relative feedback mode

On release 3431, choosing one actually scored movement instead of the failed ordinary one changed vertical outgoing velocity from −0.887 to +2.932 m/s, even though contact radius barely changed. On release 5530, a different physical correction also rescued an identical offer. TT142 asks whether both support the same continuously timed residual to the ordinary direct joint commands. It does not learn or issue either absolute stroke. [Locked source pairs and qualification](protocol.json)

The source pairs have the same actual far strike and near bounce and the same issued control prefix before the corrected movement. All four source tapes were reproduced through the assessed prefixes using the original clamped SO-101 fixture and live TT37. The screen aligns the actually issued paid-minus-missed joint rate differences by continuously estimated ball-to-blade closing time, not the contact tick in the original tape. It derives the blade frame from joint encoders and existing structural calibration. The incoming ray and gravity define a relative lateral, longitudinal and vertical frame. A local kinematic map expresses a command difference as blade linear motion and change in normal, scaling the normal by the existing order of blade radius. These are actuator-command directional estimates, not a fitted inverse contact model. For independent label validation, the evaluator compares actual native separation velocities with a public stereo estimate obtained after the hit and before another contact. The evaluator's interval markers would not enter a live policy. [Exact replay and cue-level evidence](comparison.json)

| Source paired offer | Native achieved difference, lateral / forward / up (m/s) | Causal stereo difference (m/s) | Stereo-to-native direction cosine |
|---|---:|---:|---:|
| 3431 | 0.704 / −0.659 / 3.819 | 0.641 / −0.819 / 3.410 | 0.998 |
| 5530 | 0.117 / 0.327 / 0.011 | 0.110 / 0.291 / −0.035 | 0.990 |

The label is optically distinguishable in both cases, but the two physical outgoing changes were almost orthogonal. Their cosine was −0.067. Accounting for the different incoming velocities at the two contact times made the cosine of across-contact velocity changes −0.124. The signed actuator-rate effects over five shared relative closing phase bins also did not align, with cosine −0.212. The sealed common-mode gate required +0.65 and +0.50 for outgoing and motor alignment, respectively. The screen cost 9.71 CPU seconds and replayed 692 existing controls. No residual was installed, no new trajectory was issued, and no fresh physical transfer is claimed. Two independent examples cannot exclude a controller with multiple correctly gated effect modes. They do reject combining these particular episodes as evidence for a single signed correction.

TT44 fitted early pulse amplitudes by actual search. TT45 mapped optical errors into a joint correction. TT53 learned a low-dimensional joint-path span from paired differences and used optically timed, equal-budget probes. TT58 and TT132 recalled achieved paths. This screen instead asks if fresh causal relative closing geometry can align the **instantaneous** signed command differences and their physically achieved outgoing effects before another controller is warranted.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt142_feedback_impulse seal
python -m scripts.experimental.tt142_feedback_impulse compare
python -m pytest -q tests/test_tt142_feedback_impulse.py
```
