# CL142 · Two table attachments sufficed on four more first drops

[Plan](PROTOCOL.md) · [Runner and scoring](../../scripts/continual/calibration_repeat.py) · [Results](results.json) · [Previous experiment](../cl141_visual_calibration/README.md) · [Video from the previous panel](../cl141_visual_calibration/first-drops.mp4)

**Both the eight-game and sixteen-game fits kept the ball up for four seconds on every new release.** This replicated the benefit of transferring a continuous wrist correction on different tools, seeds and dynamics. It reused the same table experience. The early fit received 15 public measurements from the first two training attachments, +.10 and −.10 radians, in the first eight table games. Each first drop used a different tool from training, a wrist camera fixed relative to the gripper and no previous bouncing samples.

| Correction | +.025 rad | −.025 rad | +.205 rad | −.205 rad | Active at 4 s |
|---|---:|---:|---:|---:|---:|
| First 8 games | 12 | 11 | 12 | 11 | 4/4 |
| All 16 games | 12 | 11 | 12 | 11 | 4/4 |
| None | 12 | 11 | 1 | 1 | 2/4 |
| Signed .12 rad | 2 | 1 | 2 | 1 | 0/4 |
| Last reading | 1 | 1 | 1 | 1 | 0/4 |
| Successful shots only | 12 | 11 | 12 | 11 | 4/4 |
| Faults only | 12 | 11 | 12 | 2 | 3/4 |
| Full fit, bounce updates locked | 12 | 11 | 12 | 11 | 4/4 |
| Supplied exact angle | 12 | 11 | 12 | 2 | 3/4 |

Each cell counts consecutive verified flights from release in native simulation. The two dynamics profiles differ from CL141 and reverse the gravity direction associated with positive and negative angles. The first rises with the full fit were 143, 173, 154 and 185 mm. At −.205 rad even the supplied angle lost the ball after two. Angle accuracy alone cannot guarantee the next flight. The earlier and full fits had mean errors of .00645 and .00691 rad. The four-game fit, which had only ever seen one attachment, had .15383 rad error in the visual probe. Only the eight- and sixteen-game fits were tested behaviorally.

All 36 trials were independently replayed, including public command reissue. Minimum simulated blade-to-gripper clearance 2.496 mm. Worker CPU seconds 282.66 excluding final scoring. The table calibration had identical outputs on the original queries before and after, as expected from separate state. Testing a shared state that changes during bouncing and then actually playing table tennis again is still needed.

**Boundaries.** The acquired element is a mapping from the red blade axis to the tool correction learned from impact observations. The hand-designed bounce behavior and nominal lens calibration were already available. Both single-sign fits were useful on different tools, with no gain over legal-only from pooling them. The locked controller tied on both panels. The clean simulated colors, unchanging compact optics and four-second observation window limit the claim. No evidence of physical safety or operation.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional native regeneration, slots 0 through 3, changes timing receipts
# .venv/bin/python -m scripts.continual.calibration_repeat 0
.venv/bin/python -m scripts.continual.calibration_repeat
.venv/bin/python -m pytest -q tests/test_calibration_repeat.py
```
