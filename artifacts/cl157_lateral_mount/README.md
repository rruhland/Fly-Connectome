# CL157 · A lateral change often needs no correction

[Protocol](PROTOCOL.md) · [Intervention](../../scripts/continual/lateral_mount.py) · [Scoring](../../scripts/continual/lateral_mount_score.py) · [Results](results.json)

Move the stand, arm and gripped blade together under the same incoming ball. Subtract the candidate translation from the lateral camera reading during preparation, strike and optical refresh. Centered placement and no correction reproduced all 155 CL151 command sequences and triplets of awards. The intervention kept ball, velocities and grasp intact. No clearance failures at the cuts. These are native simulated alternatives at a common receiving state with recorded external optical packets. They do not reproduce the lead-in rally on the changed body.

| Panel and actual placement | No correction | Matched | Opposite | Matched gains / losses vs none |
|---|---:|---:|---:|---:|
| Practice 103 left | 38 (27) | 43 (36) | 8 (4) | 13 / 8 |
| Practice 103 right | 47 (37) | 48 (39) | 18 (13) | 7 / 6 |
| A 23 left | 12 (9) | 11 (11) | 2 (2) | 1 / 2 |
| A 23 right | 10 (8) | 11 (8) | 2 (1) | 2 / 1 |
| B 29 left | 13 (11) | 16 (13) | 5 (4) | 5 / 2 |
| B 29 right | 11 (9) | 14 (9) | 7 (4) | 5 / 2 |

Stable returns in parentheses. Zero-correction awards changed between displaced mounts on 23, 6 and 8 inputs respectively. In A the matching action easily beats the opposite but gives little benefit over staying put. In B the correction helps but still loses two previous returns for each placement. **Stop before training a mount filter.** A large cost to moving the wrong way is insufficient evidence that tracking the correct direction would help. Cost 174.18 worker CPU seconds.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.lateral_mount
.venv/bin/python -m scripts.continual.lateral_mount_score
.venv/bin/python -m pytest -q tests/test_lateral_mount.py
```
