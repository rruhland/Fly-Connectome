# CL1983 · Can the arm learn a better starting posture from one miss?

**It can read drift. Changing posture costs useful range on weak rebounds.** Carrying one optical signal helped in variable-rebound practice. With the paired cameras, it helped modestly on those conditions and gained nothing overall on weaker rebounds. Do not substitute this for the attended player.

[Initial pilot](pilot.json.gz) · [Joint practice](LEARN.md) · [Paired test](PAIR.md). A +4° tilt or roughly −25 rad/s initial spin could each account for the direction seen in [Desk 65](../cl1950_measured_mirror/README.md). Make both possible, mix them, and also use neutral and opposite drift. On the tilted pilot, a settled adjustment of −18 counts on each pitch reduced median signed displacement between impacts from 42.6 mm to 2.5 mm where measurable, but openings fell from 64 to 34 of 96.

Every condition gets the same initial drop with the earlier Desk motor. After a visible low, store lateral movement over the next three reads. Learn a rate sensitivity and a settled offset for each pitch by population search. Practice uses the same active weights, seed, batches and update count for four learning conditions. Posture starts with a −8 count bias per unit signal informed by the pilot. The other offsets start at zero. Reset erases the signal with the rest of the same fit intact. The offset counts against the entire simulated travel allowance. The extra 24-read setup movement and 32-read wait happen without a ball. Keep the release in the world. No targeting to the new face.

| Second drops | Desk | Constant offset | Reset | Adapt | Reversed signal |
|---|---:|---:|---:|---:|---:|
| Simplified weak, 384 | 250 | 240 | 249 | 252 | 152 |
| Simplified variable, 384 | 341 | 400 | 375 | 550 | 203 |
| [Paired weak](proxy-0.json.gz), 96 | 46 | 40 | 42 | 42 | 33 |
| [Paired variable](proxy-1.json.gz), 96 | 54 | 61 | 67 | 72 | 50 |
| [JPEG weak](mjpg-0.json.gz), 8 | | | 3 | 2 | |
| [JPEG variable](mjpg-1.json.gz), 8 | | | 5 | 6 | |

Totals count consecutive powered returns from impact two with normal face speed over 50 mm/s and rise ≥45 mm before expiry. On simplified variable settings, 157 pairs and 45 triples vs reset 64 and 13. Fixed posture had 73 and 18. On weak settings toward the tip, adapted openings fell to 93 from 116 reset and 124 Desk.

With the paired proxy only 54/96 first drops in each group gave evidence. Across both groups the sign matched all 90 observed nonzero imposed directions. That leaves 67 nonzero directions without a signal, plus 35 neutral cases. Relative to reset, adapted weak second drops gained five openings, lost eight and gained three pairs. Variable gained five openings and lost five, gained four pairs and lost two. At ≥50 mm, 26 weak openings vs 33 reset, 49 variable each. Measured jerk per speed in variable rose 404 to 415 s⁻², with fewer residual counts traveled after expiry, 5.31 to 2.43. Extra preparation costs about 22 counts of measured path in simplified practice. The JPEG subset overlapped proxy cases and tied at eight returns. No independent confirmation or device evidence.

[Protocol](PROTOCOL.md) · [Results](pairs.json.gz) · [Code](../../scripts/continual/drift_practice.py) · [Tests](../../tests/test_drift_practice.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.drift_practice_pilot
.venv/bin/python -m scripts.continual.drift_practice_train
.venv/bin/python -m scripts.continual.drift_practice_score
.venv/bin/python -m scripts.continual.drift_practice_pair proxy
.venv/bin/python -m scripts.continual.drift_practice_pair mjpg
.venv/bin/python -m pytest -q tests/test_drift_practice.py
```
