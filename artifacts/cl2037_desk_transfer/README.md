# CL2037 · From two full images to actual movement

**The extra drift update did little on the measured-response models.** On 60 simulated releases the first useful rebound after the initial landing improved from 27 with the original memory to 28. Only two offers in either case reached a second powered rebound. The median remained zero. Motion remains disabled on hardware.

Every arm starts stationary. Each of 12 installations offers five drops, including an angled grip and a camera remount and restoration, under one of four ball laws and three signed actuator fits from [CL2019](../cl2019_receipt_court/README.md). Each player starts from the same [CL1992](../cl1992_edge_return/README.md) acquisition. Update the existing memory from earlier outcomes, then compare with the additional [CL2032](../cl2032_drift_memory/README.md) lateral update and a frozen control. They see their own public body readings and delayed optical marks from a fixed camera and rotated gripper camera. An empty observation supplies an angle estimate. The decoder has no arm-model, drop or world labels. The exposures use 11 samples and synthetic hands. Independent public reissue matched 21,600 decisions across both camera paths and three players.

## Is this useful play?

Count from the second contact, crediting consecutive upward hits through the decision window. The stricter criterion also requires at least 45 mm of both vertical rise and separation from the moving face at the same sample. The conventional criterion is easier. Keep all offers, including missed triggers.

| Simulated camera and memory | Conventional first / pair | Stricter first / pair | Stricter pair at 50 mm |
|---|---:|---:|---:|
| Projected, frozen | 35 / 11 | 27 / 1 | 0 |
| Projected, prior updates | 44 / 11 | 27 / 2 | 1 |
| Projected, additional drift | 44 / 13 | 27 / 2 | 1 |
| MJPG, frozen | 34 / 9 | 27 / 2 | 0 |
| MJPG, prior updates | 45 / 10 | 27 / 2 | 0 |
| MJPG, additional drift | 45 / 10 | 28 / 2 | 0 |

No stricter triple. On MJPG, drift changed the action on 24 offers vs prior updates, 23 before the second impact. The only net stricter gain disappears when its installation is excluded. A [separate diagnostic](ATTRIBUTION.md) switches the actuator and angle measurement on the projected path. Check the `crossed` table in the results. The size of the actuator effect warrants practice on varied measured responses.

## What the cue means

With two 640 × 480 MJPG images per read, the drift learner activated on 58/60 offers before first impact at a median lead of 35.8 ms. There was a nonzero issued motion on 57, but a sampled position change of at least half an encoder count strictly before first impact on **22**. A threshold crossing in the synthetic joint path is a proxy for a resolvable movement. No player received credit for powering the first landing.

[Stationary observation check](SUPPORT.md) · [Implementation](../../scripts/continual/desk_transfer37_support.py). Across 72 held or supported offers the paired optical descent fired 59 times. The stricter detector fired 31 times. Requiring the fingers to separate in both views left 12 false cues, all suspensions. For six of those the recorded pixels were identical to a free release through the cue. That cross-view test picked up all 12 ordinary releases and zero of 12 oblique releases. None of these tests authorizes automatic movement. The images, motors and arm trajectories are simulated. No live launcher or settings changed.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/desk_transfer37.py) · [Tests](../../tests/test_desk_transfer37.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.desk_transfer37 proxy 0 1 2 3 4 5 6 7 8 9 10 11
taskset -c 0 .venv/bin/python -m scripts.continual.desk_transfer37 mjpg 0 1 2 3 4 5 6 7 8 9 10 11
taskset -c 0 .venv/bin/python -m scripts.continual.desk_transfer37_compare
taskset -c 0 .venv/bin/python -m scripts.continual.desk_transfer37_support
taskset -c 0 .venv/bin/python -m scripts.continual.desk_transfer37_score
.venv/bin/python -m pytest -q tests/test_desk_transfer37.py
```
