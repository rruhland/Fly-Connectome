# CL1808 · The wrist check kept six recoveries on a nearly stationary camera

**The local wrist line kept the six first side readings that enabled [CL1794](../cl1794_side_play/README.md) to turn six blank drops into pairs.** At the original exposure age it kept seven of eight natural blanks. With 16 ms more hidden age it kept all eight. It rejected all 16 coherent displacements at each age. The wrist alone also matched four of 12 unlaunched readings, rising to eight with older images. A simulated −6° turn lost every first recovery. Both the [primary screen](PROTOCOL.md) and [turn robustness check](YAW.md) failed.

These are passive measurements on the old simulation. Preserve the current player, release evidence, limits and stop. No change to control, launcher, permission, hardware or qualification. No private data or reserved starts.

## What the two cameras could verify

On a fixed camera a nearly straight flight often follows a line in the image. The [CL1805](../cl1805_gripper_line/PROTOCOL.md) local check estimates that direction from earlier downward movement relative to the first six distinct wrist exposures. Use the full orange centroid and a new paired wrist stamp at most 68 ms old. Require two downward steps of at least .4 resting radii and transverse error at most .65 radii. The additional streak check requires 1.1 resting radii of apparent travel. No cross-drop prior, training, threshold changes, camera poses or contact labels enter the check. The counterfactual older stream uses its own earlier detections.

On the original blank positions, [CL1792](../cl1792_side_mix/README.md) found a genuine center within half a radius in all eight side images. It also proposed all 16 moving substitutes displaced ±40 mm along world X, close to the side viewing direction. Its empty and stationary substitutes all failed. Change both views coherently on the corresponding asynchronous exposures, or change just the side view while leaving the original wrist image intact. Keep all earlier images genuine.

| Wrist test with CL1792 | First recoveries / 6 | All blanks / 8 | Coherent shifts accepted / 16 | Side-only shifts accepted / 16 | Wrist alone on holds / 12 |
|---|---:|---:|---:|---:|---:|
| Vertical | 0 | 0 | 7 | 0 | 4 |
| Local line | 6 | 7 | 0 | 14 | 4 |
| Local with streak | 6 | 7 | 0 | 14 | 4 |
| Vertical, 16 ms older | 0 | 0 | 8 | 0 | 8 |
| Local line, 16 ms older | 6 | 8 | 0 | 16 | 8 |
| Local with streak, 16 ms older | 6 | 8 | 0 | 16 | 8 |

Each vertical false match was the positive X displacement. The local line also accepted a stationary wrist substitute on every blank where it accepted the genuine wrist exposure. The streak requirement removed those seven and eight false matches, yet retained the unlaunched matches. Unlaunched means the player remained inactive. The held object can still move down in the image. No original held side proposal passed CL1792. Pairing with [CL1793](../cl1793_side_mass/README.md) moving area gave the same genuine results and zero shifted matches on blanks even with side-only substitutions. That area filter had already rejected every such substitute on its own.

The other 64 drop observations included 12 deliberately omitted readings and 52 ordinary detections. Of the omitted readings, 11 had fresh wrist packets and all 11 matched at both ages. They stayed omitted. On the 52 ordinary detections 48 had fresh packets. The wrist alone matched 32 then 37, and 22 at each age coincided with a genuine-image CL1792 proposal. These are comparisons outside recovery. Replacing the ball can itself alter the ordinary detector's output. The test measures optical ambiguity at previously blank positions, without replaying that detector on the alternative side images.

## The read arrived after contact

For 178405–08 and 178423–24, the first recoveries all reached the 266.67 ms host read, **45–58 ms after first contact** and before the ordinary stop at 300 ms. The actual exposure midpoint preceded contact on five, then six with extra age. At the read, midpoints were already 52.75–71.72 ms old, increasing to 68.75–87.72 ms. Host stamp age understates exposure age. There is no evidence here that extra processing would fit before the decision.

The two later losses on 178423–24 reached the 300 ms read itself. Grade these against the ordinary history even though the changed player used both proposals. On 178423 the genuine wrist centroid went from row 421 to 363 after reversal. The older stream still saw downward movement from row 379 to 399. Its additional match at expiry cannot establish a continuing descent. No recovery here demonstrates a new power or authorizes delaying expiry.

## How much did the lens move?

Measure pose at each simulated exposure midpoint relative to the first paired view. On the six first recoveries the original wrist eye moved at most 1.225 mm and rotated at most .169°. The older view reached just .022 mm and .013°. An active arm gave little evidence about larger turns. After seeing those measurements, we locked a [supplemental replay](YAW.md) adding gripper yaw about a point .30 m behind the blade. Each turn builds from 150 to 220 ms. Recompute all affected samples of both age histories. Keep the world ball, side images and original motion record fixed. The intervention isolates viewpoint and intentionally breaks consistency with physical play.

| Added final yaw | First / 6 | All / 8 | First, older / 6 | All, older / 8 |
|---|---:|---:|---:|---:|
| −6° | 0 | 0 | 0 | 0 |
| −3° | 6 | 7 | 5 | 7 |
| 0° | 6 | 7 | 6 | 8 |
| +3° | 6 | 7 | 6 | 8 |
| +6° | 4 | 5 | 5 | 6 |

No coherent displacement passed. On the six first exposures at −6°, actual camera rotation reached 4.29–5.89° nominally and 2.19–4.64° with older images. The detector still measured all six downward movements in each stream. Cross-line errors rose to .887–1.145 and .775–1.140 radii, all exceeding .65. Before taking this approach into play, test compensation for camera movement using only available measurements. Preserve checks against held objects, side-only clutter and reversals. These six drops cover only two quick setups in one side-camera family. The historical renderer uses three wrist shutter samples and draws the ball over occluders.

## Reproduction

[Wrist acquisition](../../scripts/continual/wrist_motion_check_images.py) · [Observer and comparison](../../scripts/continual/wrist_motion_check.py) · [Main results](results.json.gz) · [Yaw replay](../../scripts/continual/wrist_motion_check_yaw.py) · [Yaw results](yaw.json.gz) · [Tests](../../tests/test_wrist_motion_check.py) · [Checksums](files.sha256)

Reproduce [CL1784](../cl1784_travel_play/README.md) through [CL1788](../cl1788_wrist_streak/README.md). All 2,100 reads and contact records matched. Check 651 rendered wrist frames at both ages against the original decoded image hashes and verify 645 original packet pairings. Only paired observations can contribute. Verify the actual CL1794 moving-area proposals, simultaneous wrist packets and unchanged trajectory prefix before each first recovery. Recheck pinned inputs at acquisition and grading. Recorded CPU time was 214.62 seconds for the primary replay and 53.05 for the follow-up, 267.68 total before rounding. Nine tests passed.

Use Python 3.12.14, NumPy 2.5.4, OpenCV 4.12.0 and the [CL1725 environment](../cl1725_preparation_effect/README.md) from the repository root. The primary acquisition checks existing files in place. For a fast replay from measurements omit that command. The yaw command reuses existing yaw measurements. To rerender the yaw cases in a separate copy, remove the six yaw-N.json.gz files and yaw.json.gz first. The checksums cover the archived run. Fresh acquisition records new CPU times and hashes.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.wrist_motion_check_images 0 28
.venv/bin/python -m scripts.continual.wrist_motion_check
.venv/bin/python -m scripts.continual.wrist_motion_check_yaw
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_wrist_motion_check.py
sha256sum -c artifacts/cl1808_wrist_motion_check/files.sha256
```
