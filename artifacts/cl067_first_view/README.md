# CL067 · Wrist correction failed after a change of grip and game

[Protocol](PROTOCOL.md) · [First frames](frames.npz) · [Capture](../../scripts/continual/first_view.py) · [Readout](../../scripts/continual/first_view_score.py) · [Results](results.json)

**Stop before motion.** Both the log solid angle and the apparent aspect ratio always chose the uncorrected action, matching 5/15 assemblies. Raw pixel count matched 7/15, including zero of three with nominal aim. Even nearest table medians with true tool labels matched only 5/15 using solid angle or aspect. All 15 masks passed visibility checks. These are five views of each of three tools, not independent performance trials.

Table practice used a 92 mm blade offset. The bounce scene uses 98 mm for jaw clearance. With nominal optics the standard blade covered about 0.296 steradians at release compared with the table median of 0.323. The other two changed by similar amounts. That shift exceeds either change from ±0.12 rad twist at the table. The red silhouette includes a cutout from the jaws and handle. Its aspect ratio also changes with geometry. The game, pose and rendering changed together here, so separating the length effect requires a paired table intervention.

No bounce experience or commands. Physical matching checks only which wrist roll offset counteracts the twist. These data cannot tell how many flights the resulting controller would produce. Capture took 7.05 CPU seconds.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.first_view
.venv/bin/python -m scripts.continual.first_view_score
.venv/bin/python -m pytest -q tests/test_first_view.py
```
