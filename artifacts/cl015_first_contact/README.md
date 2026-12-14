# CL015 · The first stroke was already reversing at contact

[Protocol](PROTOCOL.md) · [Results](results.json) · [Recorder](../../scripts/continual/first_contact.py)

We reconstructed all 16 [CL006](../cl006_compact_drop/README.md) simulated tapes from public detections, encoders and references. Every command, physical event, measured joint and reference matched. An isolated diagnostic then replaced position estimates with exact positions on the same visible ticks, retaining the two-sample velocity difference. That control issued the first 16 commands and held through the first apex. No rebound update occurred before the hold. It has no role in the deployed learner or its training. Its eight tapes received independent native reissue and clearance checks.

| Condition | Table lead rise (mm) | 50 ms rise | Table lead with exact position | 50 ms with exact position |
|---|---:|---:|---:|---:|
| Native | 224.8 | 172.3 | 191.2 | 156.8 |
| 40% extra paddle mass | 221.9 | 178.7 | 196.2 | 158.5 |
| 30% lower servo gain | 221.7 | 161.3 | 215.3 | 152.8 |
| Both | 194.7 | 155.3 | 200.4 | 151.5 |

The goal was a 120 mm rise. With exact observations, the error difference between leads still exceeded 20 mm in all four comparisons. Removing optical error helped by at least 20 mm only in the first two. This is one release with four related interventions. It cannot establish a reliable preferred lead across releases.

The compact wrist detector first saw the ball at tick 6 on native. The first stroke command came at 10 and contact at 13.5. The table lead advanced the initial reference by 4.56 mm downward, compared with 3.33 mm for the fixed lead. Encoders indicated 2.64 vs 1.91 mm actual downward motion in that first step. Just before contact, the table oscillator requested −0.108 m/s normal speed. At first collision the surface was already moving upward at +0.060 m/s along the normal, vs −0.002 m/s with the fixed lead. We reconstructed surface speed from the native rigid body twist including rotation at the projected ball center. The 61.24 ms delay was estimated for periodic motion. Starting this close to the first hit tests the initial transient.

The table lead's first three offsets from blade center were 20, 58 and 90 mm. The third reached the rim. The 50 ms control stayed at 19, 38 and 47 mm over those contacts and continued. These are descriptive paths. Headline comparisons concern only the first hit and rise.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional full reissue
# .venv/bin/python -m scripts.continual.first_contact capture
.venv/bin/python -m scripts.continual.first_contact report
.venv/bin/python -m pytest -q tests/test_first_contact.py
```
