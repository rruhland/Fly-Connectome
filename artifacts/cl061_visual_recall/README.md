# CL061 · Remember a movement by the wrist view of a tool

[Protocol](PROTOCOL.md) · [Image capture](../../scripts/continual/recall_capture.py) · [Learner](../../scripts/continual/visual_recall.py) · [Results with action and outcome histories](results.json) · [Tests](../../tests/test_visual_recall.py)

**Wrist appearance helped the direct player choose a movement under changes in blade attachment. The benefit of continuing to update remains unresolved.** On the primary panel the learner gained 29 stable awards and displaced seven vs using the ordinary action throughout. On rapid it gained eight and displaced one. After tilting the lens by about seven degrees it gained 29 and lost eight on primary, gained nine and lost three on rapid.

Use a compact 384 × 288 gripper camera with 124° vertical field of view and the approximate [CL037](../cl037_self_view/README.md) placement. The player still takes its ball observation from the original external cameras. This adds one passive image before each swing. The original extended camera housing is hidden for this view. Body mass and contact dynamics stay unchanged. The alternate aim is a rotation vector of (5, −3, 4) degrees. The photo suggests this general mounting arrangement but gives no exact calibration.

During earlier practice try one cyclic action per input per attachment on 87 historical inputs. Keep the angular size of the red blade in the wrist image, the action and its score. All 261 earlier records are available to the warm learner. The angular size sums each red pixel's solid angle from known lens intrinsics. Weight observations by proximity in log angular size and estimate the success fraction of each movement. Choose one of the three bounded wrist actions in [CL059](../cl059_blade_rotation/README.md), then append its score. The player receives no equipment label, camera shift, native information, alternative returns or perturbation results. Practice and evaluation launches are separate.

| Learner | Primary | Rapid | Primary, tilted | Rapid, tilted |
|---|---:|---:|---:|---:|
| Carry | 164 / 142 | 92 / 59 | 163 / 141 | 93 / 58 |
| Earlier memory frozen | 164 / 138 | 94 / 58 | 162 / 138 | 94 / 56 |
| Reset to earlier each launch | 162 / 138 | 96 / 60 | 160 / 138 | 96 / 58 |
| Cold | 164 / 135 | 79 / 50 | 166 / 138 | 76 / 46 |
| No image or original action | 154 / 120 | 86 / 52 | 154 / 120 | 86 / 52 |
| Raw pixel count | 168 / 148 | 95 / 63 | 169 / 137 | 79 / 48 |
| Update on wins only | 160 / 141 | 95 / 59 | 158 / 138 | 95 / 59 |
| Update on faults only | 166 / 140 | 87 / 55 | 164 / 138 | 89 / 56 |
| Mismatched tool images | 145 / 112 | 67 / 41 | 144 / 111 | 69 / 44 |
| Cycle after faults | 155 / 130 | 64 / 41 | 155 / 130 | 64 / 41 |

Legal / stable awards. Stability requires both 1 mm checks as well as nominal success. Each column sums six dependent A → B → A orders on the same 55 or 61 historical inputs as [CL060](../cl060_equipment_memory/README.md), 330 or 366 decisions per role. These are isolated native strokes. A changed action cannot alter the next ball. First five decisions of each block totaled 56 stable on primary vs cold 51 and frozen 54. Revisit totals were 52 vs cold 48 and frozen 54. On the original attachment, carry and frozen tied at 54 stable on primary and 20 on rapid. See results for all conditions including the other constants.

On primary, legal wins tied cold with ordinary aim and fell three short with tilted aim. The scheduled prior criterion failed. Carry also failed to beat reset and both single-outcome controls on rapid. No claim that these data demonstrate the benefit of both kinds of ongoing feedback.

**Why normalize the image?** Nearest earlier median size identified the attachment in 331/348 ordinary views by solid angle vs 346/348 by raw pixels. Under tilted aim this became 333/348 vs 116/348. This check uses labels after play and does not affect action choice. Every mask passed visibility checks. Sensor robustness is useful even when the underlying stroke cannot handle many rapid balls.

Two captures reproduced all 609 RGB pair hashes and all evaluator decisions. An initial cleanup error after images were saved was fixed by closing the worker's renderer context explicitly. The verified capture took 67.67 CPU seconds and analysis 0.94, plus 57.68 and 0.62 respectively for the first run. All red masks, sample views and image hashes are saved. No new action trials or real-world hardware.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional recapture changes timing metadata
# for slot in 0 1 2; do .venv/bin/python -m scripts.continual.recall_capture "$slot"; done
.venv/bin/python -m scripts.continual.visual_recall
.venv/bin/python -m pytest -q tests/test_visual_recall.py
```
