# CL1925 · Ball recognition when the paddle changes

**Reject choosing the movement by the apparent ball type alone.** On 48 fresh simulated drops the CL1924 readout made 89 powered lifts on its own. Selecting it from the previous optical context made 79 on steady balls and 77 with two hidden changes. Even supplying the **current true material** would give only 81 with that mapping. A motion that was less successful with constant restitution in CL1916 now also beat rehearsal on that ball, 38 to 30. Both the learned motor and the setup roster changed between studies. This test cannot attribute that reversal to vibration alone.

[Independent arms](../../scripts/continual/switch_evidence.py) · [Reissue](../../scripts/continual/switch_evidence_verify.py) · [Chronological comparison](../../scripts/continual/switch_evidence_score.py) · [Chosen actions](history.json.gz)

Use the new four two-mode vibration models in the generator, different camera, body and release draws with all camera frames responsive to actions. These are illustrative uncertainties. The first mode of one setup has frequency and decay near a single ambiguous no-ball fit. No validated physical identification. Each of 24 releases was played against both impact laws and both policies with separate images. All 96 trajectories were checked by independent simulation and all four holds stayed inactive. Two trials (same release 192511 in both laws) failed to activate. Both methods missed the opening on 192507 under constant restitution. These three failures count. No fourth lift.

## Paired chronological results

Mixed denotes the [CL1924 independent readout](../cl1924_joint_surplus/README.md), replacing the original mixed weights in this study. It is fixed **between** drops. Both actions use an online encoder observer from Ready within the drop. Compare [CL1923](../cl1923_contrast_filter/README.md) and [CL1913](../cl1913_rebound_curve/README.md) on completed chosen public observations only. Each row uses the same release roster. Numbers in each cell are steady / changes at drops three and five, both starting orders. Minimum timing scores use 13 shifts through ±10 ms. Control groups are correlated. No learning across the four setups.

| Selection | Powers | Timing floor | 50 mm / same with changes | Pairs | Triples | Rapid measured turns |
|---|---:|---:|---:|---:|---:|---:|
| Rehearsal | 70 / 70 | 65 / 65 | 63 / 63 | 25 / 25 | 0 / 0 | 16 / 16 |
| Mixed | 89 / 89 | 78 / 78 | 82 / 82 | 31 / 31 | 13 / 13 | 105 / 105 |
| CL1923 context | 79 / 77 | 71 / 69 | 70 / 67 | 25 / 26 | 9 / 6 | 60 / 58 |
| CL1923 last only | 78 / 77 | 71 / 70 | 70 / 69 | 25 / 25 | 8 / 7 | 59 / 58 |
| CL1913 carry | 85 / 85 | **80 / 79** | 77 / 77 | 33 / 34 | 7 / 6 | 67 / 62 |
| CL1913 latest | 82 / 81 | 78 / 76 | 75 / 73 | 30 / 30 | 7 / 6 | 52 / 54 |
| Hindsight | 96 / 96 | 81 / 81 | 85 / 85 | 38 / 38 | 13 / 13 | 62 / 62 |

Only four of the 13 mixed triples survived all timing shifts at 45 mm, three at 50 mm. Compared with rehearsal, mixed gained 13 pairs but lost seven. On steady balls jerk per speed rose from 439–440 to 535–537 at comparable speeds, measured settling travel from .08–.09° to .42–.50°. The stronger mixed result fails the motion test. CL1913 carry lost two rehearsal pairs and three mixed pairs on steady balls. It made more pairs than either and ranked well for the timing floor, at a movement cost. It correctly matched the physical response on just 28 of 48 steady selections using the original material mapping. Identifying the response of a setup to a movement may matter more than naming a ball.

Across all ten choices of two change positions in a six-drop history, CL1923 context made 76–81 and CL1913 carry made 83–86. No schedule beat always mixed. These are resamplings of the same records. No hardware, new settings or live actions. For reissue use the separate verification module below. It binds the independent copy of the rate function imported by the archival scorer, which otherwise expects the older 30 coefficients.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/switch_evidence.py) · [Tests](../../tests/test_switch_evidence.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.switch_evidence 0
.venv/bin/python -m scripts.continual.switch_evidence 1
.venv/bin/python -m scripts.continual.switch_evidence_verify
.venv/bin/python -m scripts.continual.switch_evidence_score
.venv/bin/python -m pytest -q tests/test_switch_evidence.py
```
