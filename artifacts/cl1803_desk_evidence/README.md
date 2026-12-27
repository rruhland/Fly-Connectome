# CL1803 · Can the side camera check the marks that failed on Desk 65?

**The blank-only fallback had no opportunity in the first 150 ms of these eight recorded activations.** All 39 side frames carried a ball detection. Twelve had an apparent radius above the historical size limit. We tested an independent measurement at exactly those times on synthetic reconstructions. With shading and a moved camera, the observer rejected three genuine balls and accepted a ball 40 mm nearer on each of the three images. Keep it offline.

[Local numeric check](START.md) · [Download reader](side-search.zip) · [Protocol](PROTOCOL.md) · [Reconstruction](../../scripts/continual/desk_evidence_render.py) · [Score](../../scripts/continual/desk_evidence.py) · [Results](results.json)

![Every reconstructed detection is smaller than the held reference. On 51, 52 and 54 a closer substitute meets the learned size criterion and the genuine ball fails it.](size.png)

## What was available on the arm

The [Desk 65 public extracts](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) identify the twelve slots on 51–55, 57 and 58. [CL1292](../cl1292_ready_report/README.md) and [CL1708](../cl1708_row_exposure/README.md) previously counted these early detections. Each of the twelve had a reconstructed position, a read after activation, 11.77–32.42 ms between host stamp and read, and no timestamp retained in the historical phase observer after the batch. [Reactive 8](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_rebound8.py) clears its history on such an enlarged mark. Other checks can also fail. [CL1794](../cl1794_side_play/README.md) intervenes only when the ordinary detector reports no ball.

The four actual blanks came much later. On 57 they arrived at 666, 733 and 767 ms. One missed the simulated 9 ms age requirement and the earlier ball-to-face coordinates were incomplete. On 56 a blank at 966 ms followed an apparent descent in coordinates relative to the face. The extract cannot establish a descent in absolute image coordinates, an active command, camera exposure age or a recoverable image.

## Testing the size check on the same paths

The extracts contain no pixels. [CL711](../cl711_desk_cameras/README.md) reconstructed each path from observed relative positions and modeled blade motion. We repeated the original and moved camera views through the early window. For each mount the five synthetic held frames per activation gave the archived reference. All original side images matched the reference renderer, and all recorded side presence flags, face flags, gaps and radius ratios in the CL711 prefixes reproduced exactly. We also applied [CL1795](../cl1795_side_realism/README.md)'s nonlinear light integration, alone and with sphere shading. The same eight physical histories underlie each row.

**None of the six views reproduced the physical size problem.** At the twelve times when the recorded ratios were 1.482–1.615, the ordinary synthetic detector gave .427–.926 when visible. We imposed the challenges by timestamp. The comparison asks whether a separate pixel measurement could work on the reconstructed trajectories. Radius accuracy and the cause of enlargement on the real camera remain unknown.

At each challenge, hide the current synthetic detection from [CL1797](../cl1797_side_response/README.md), keep the pixels, and test against the mean projected center over the shutter interval. Exclude earlier challenged marks from forecasts and appearance learning. On other frames keep the synthetic tracker's own chronology. [CL1799](../cl1799_camera_reuse/README.md) uses earlier drops when a local lesson is missing. Each mount and response starts independently with empty memory. No proposals or alternatives teach.

| Mount and response | Ordinary center | Reset | Nearest four | First 51 | Both 51–52 | Substitutes accepted, nearest / reset |
|---|---:|---:|---:|---:|---:|---:|
| Base, original | 12 | 10 | 12 | 2 | 4 | 0 / 0 |
| Base, gamma | 11 | 10 | 12 | 2 | 4 | 0 / 0 |
| Base, shaded | 11 | 9 | 10 | 2 | 3 | 0 / 0 |
| Moved, original | 12 | 10 | 12 | 2 | 4 | 0 / 0 |
| Moved, gamma | 11 | 10 | 12 | 2 | 4 | 0 / 0 |
| Moved, shaded | 11 | 8 | 9 | 1 | 2 | 5 / 3 |

Counts are measured centers within half a held radius, out of twelve, two on 51 and four on 51–52. The final two center columns use nearest four. All four later challenges on 55–58 succeeded with nearest four. All twelve met the time screen in each view. Each row has 48 single-frame alternatives, counting any acceptance even if ordinary tracking would also see the alternative. No empty, stationary or farther ball passed. There were no accepted wrong centers on genuine frames. Every primary forecast was within one held radius. All primary losses occurred at the .75 px radius check.

**Prior experience helped on just one activation.** Reset lacked area evidence twice on 52. Borrowing from 51 recovered both marks under original and gamma and just the first under shading. The moved shaded history also gained both new false accepts on 52. There were no displaced correct centers against reset. The latest four tied nearest four on every graded decision. Keeping earlier challenged centers solely for later forecasts displaced the second mark on 53 in all six views, without a gain. Its 101 ms stamp followed a 48 ms gap. Neither the observer nor appearance retrieval met the registered criterion.

## Why a looser tolerance cannot fix the three reversals

[Supplemental question after initial grades](SEPARATION.md) · [Calculation](../../scripts/continual/desk_evidence_separation.py) · [Per-curve discrepancies](separation.json)

The moved shaded view selected an exponent of 1.4 on all three reversed pairs. Absolute errors against prior apparent radius were .856, .969 and .866 px for the genuine ball and .435, .292 and .415 px for its nearer substitute. Any upper tolerance admitting one of those genuine measurements also admits the corresponding substitute. For two other false accepts, both balls passed.

In hindsight, scoring every candidate at exponent 2.2 and the unchanged tolerance separated all twelve genuine marks from all alternatives on each nonlinear view. Only 1.0 allowed a common tolerance to separate all twelve on either original view. The simulated light response is known to the grader. The observer has no such information. A useful next test would identify response from earlier independent evidence, then check it where the ordinary detector also reproduces the enlarged measurements. The experiment establishes neither that the chosen camera models describe the real device nor that intervening would preserve contact.

## Offline reader

[Plan](OFFLINE.md) · [Reader](../../scripts/continual/desk_evidence_check.py) · [Validation](../../scripts/continual/desk_evidence_offline.py) · [Numeric checks](offline.json)

The portable reader checks absolute side positions in existing non-demo Ready v3 records on a fixed upright camera. It shows missing and enlarged detections, timing, repeated radius and whether two earlier detections support a downward search. The [historical detector](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/ready_views.py) can reuse the prior radius while measuring a fresh center. Repeated values in rounded extracts cannot identify that path.

On 24 simulated [CL1784](../cl1784_travel_play/README.md) exports, the timing and geometry checks included all six first CL1794 interventions and two other natural blanks. They also included **eleven deliberately withheld detections**. The twelfth withheld frame missed the timing screen. Four unlaunched controls were rejected. The reader has no access to those cause labels. Its output cannot certify pixel evidence, distinguish deliberate interruption, extend visibility or authorize motion.

## Reproduction

Use the repository root, Python 3.12.14, NumPy 2.5.4, OpenCV 4.12.0 and Matplotlib 3.11.2 in the [CL1725 environment](../cl1725_preparation_effect/README.md). The [measurement archive](measurements.json.gz) pins both source CSV blobs and historical code. Keep the specified Git object accessible. The commands below verify the saved outputs without overwriting. To regenerate in a disposable copy, start with `measurements.json.gz`, `results.json`, `separation.json`, `offline.json`, `size.png` and `side-search.zip` absent from this study and append `--record` to the five study commands. Keep all protocols and earlier inputs.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 4 .venv/bin/python -m scripts.continual.desk_evidence_render
taskset -c 4 .venv/bin/python -m scripts.continual.desk_evidence
taskset -c 4 .venv/bin/python -m scripts.continual.desk_evidence_separation
taskset -c 4 .venv/bin/python -m scripts.continual.desk_evidence_offline
taskset -c 4 .venv/bin/python -m scripts.continual.desk_evidence_plot
taskset -c 4 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_desk_evidence*.py
sha256sum -c artifacts/cl1803_desk_evidence/files.sha256
```

[Scoring tests](../../tests/test_desk_evidence.py) · [Image tests](../../tests/test_desk_evidence_render.py) · [Reader tests](../../tests/test_desk_evidence_check.py)

All 22 focused tests passed. Timed shell invocations used 211.16 single-core CPU seconds including interpreter startup, development runs, tests and regeneration, excluding inspection. The saved render took 69.28 s and a repeat verification 63.18 s. A first 65.07 s pass supplied the same measurements and scores before moving the projected labels completely outside the camera observation loop.

Development evidence only. Public extracts and previously seen simulations with bounce practice. No changed motions, private logs, live hardware, safety changes, launchers, new starts or qualification.
