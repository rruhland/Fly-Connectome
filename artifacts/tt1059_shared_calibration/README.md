# One learned camera calibration for two SO-101 tasks

The simulated gripper uses one rigid 134° camera on the [TT1057 assembly](../tt1057_clear_fixture/README.md) with the longer paddle neck and opaque diagonal supports. The lens stayed at the same angle throughout both tasks. The optional second camera was the original left table-tennis camera, with the same pose and lens for bouncing. The player learned the wrist orientation from **two earlier table-tennis practice sequences** and used the same frozen calibration on both tasks.

| Deployment | Orientation | Table returns, two starts | Legal bounces, one drop | Valid bounce estimates |
|---|---|---:|---:|---:|
| Wrist only | Learned from table tennis | 1, 0 | **7** | 137/142 |
| Wrist only | Initial guess | 0, 0 | 1 | 38/46 |
| Left plus wrist | Learned from table tennis | **2, 1** | 4 | 81/82 |
| Left plus wrist | Initial guess | 0, 0 | 4 | 0/78 |

This is a development test on the same historical table openings and drop used in TT1057. Each table start stops at two legal arm returns or actual point end, whichever comes first. The serve earns zero. All four bouncing trials ended naturally before the 150-control limit. Using the exact survey in TT1057 earned the same table scores and seven bounces with both views still active at that limit.

The wrist-only player earned six more bounces with the learned calibration. The pair received useful measurements after learning but earned the same bounce count as its nominal control. The nominal pair had no usable optical updates during the drop. Four passive rebounds show why the observation control matters. A single drop cannot establish a repeatable improvement or transfer to new physics.

## What was learned

The known inputs are the link survey, lens intrinsics and aperture 90, 138, 65 mm in the gripper frame. The starting approximation points the lens toward the gripper origin and projects the vector (−1, 0, 1) onto its image plane to initialize the horizontal axis. It discards the installed orientation.

[TT1050](../../scripts/experimental/tt1050_wrist.py) adjusted the three angle parameters using 31 accepted paired sightings from at most 120 controls on each of two earlier motor tapes. It repeatedly solved the small rotation that makes the wrist rays coplanar with the left rays and their common baseline, downweighting large residuals. Encoder timestamps compensate for hand motion. Both training streams were ordinary native RGB. The physical angle error, evaluated only after the trials, fell from **18.52° to 0.34°**. The motors receive optical estimates, encoder and reference data. The table motor also receives public score events.

Both tasks used the same learned orientation, with separate previously trained motors. The wrist-only player needed the external camera during practice. It received only wrist imagery at deployment. The shared hardware is different from the 57° mounting tested in [TT1054](../tt1054_wrist_streaks/README.md).

[Independent command replay](replay.json) reproduced all four drop and eight table-tennis tapes. It inspected 12,439 solver and terminal states. The minimum blade-to-gripper assembly gap was 2.47 mm. The wrist-only player's seventh paid flight was followed by simultaneous ball contact with blade and handle. The independent TT1091 check verified the contact occurred after the last award and the referee gave it no credit.

## Use the saved fit

From the repository root, load [calibration.json](calibration.json) and apply it to a public link survey with the old orientation replaced. The deployment object needs no native state. The complete [runner](../../scripts/experimental/tt1059_shared_calibration.py) shows the physical setup and the two task contacts with the sensors.

```python
from scripts.experimental import tt1059_shared_calibration as transfer

memory = transfer.E.Registration(transfer._read(transfer.ROOT / "calibration.json"))
camera = transfer.Calibrated(transfer.initial(wrist_link_survey), memory)
view = camera.at(encoder_angles)
```

Run the experiment and command audit with the pinned sources already present.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src MUJOCO_GL=egl LP_NUM_THREADS=1
.venv/bin/python -m scripts.experimental.tt1059_shared_calibration run --core 4
taskset -c 4 .venv/bin/python -m scripts.experimental.tt1059_reissue
```

[Protocol](protocol.json) · [Summary](summary.json) · [Complete traces](runs.json.gz) · [Replay code](../../scripts/experimental/tt1059_reissue.py)
