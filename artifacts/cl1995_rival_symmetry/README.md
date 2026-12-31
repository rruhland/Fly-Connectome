# CL1995 · A better forecast did not yield a better action

An early forecaster learned from both sides of the table. On the 24 earlier settled losses, lateral error dropped from 178 to 48 mm and sign accuracy rose from 16 to 23. But only three of eleven high balls were recognized either way. Sending the new estimates to the movement learner **saved one earlier loss and displaced six wins**. Keep the forecaster for diagnosis.

[Training](../../scripts/continual/rival_symmetry_archive.py) removed repeated prefixes from 598 unique public examples across CL909, CL914, CL1970 and CL1979, including the 159 used by the earlier model. Each cue uses the first five public ball readings after recovery +4 and only the overhead observations through +6, available at +8. Fit odd lateral and even depth and height features by paired ridge regression. Update both from the later public ordinary cue regardless of success. Signs and mm below use that cue as target. Swapping to another arrival's images raised the all-settle lateral error to 497 mm.

| CL1987 settle, all 181 | Correct side | Lateral error, mm | High correct of 54 | False high |
|---|---:|---:|---:|---:|
| Original | 156 | 114 | 37 | 13 |
| Same method on enlarged practice | 159 | 86 | 35 | 8 |
| Reflection with fixed weights | 170 | 48 | 31 | 8 |
| Reflection with continual updates | 170 | 49 | 30 | 9 |

The [movement comparison](MOTION.md) preserved existing high preparations and avoided replacing an active one with idle. Each cell gives nominal awards and awards surviving both 1 mm changes at the same incoming cut. These are local responses from overlapping development games. The perturbations reissued the same commands. Only whole games can test opponent reactions and carried learning.

| Follow-ups | Recorded | Settle | Lateral only | Full estimate | Fixed | Large changes |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary CL1986, 139 | 115/104 | 128/120 | 127/119 | 128/121 | 128/121 | 128/120 |
| High CL1986, 149 | 125/115 | 127/117 | 126/115 | 127/116 | 127/116 | 126/115 |
| Settle CL1987, 180 paired | 156/144 | 156/144 | 151/139 | 151/139 | 153/141 | 151/139 |

All 469 follow-ups are accounted for. On zero-based game 23, serve 0, leg 3 in CL1987, the recorded arm earned an award. Before its 6.367 s contact the independent physical check found a **7.69 mm paddle/table overlap** at the check logged at 6.352 s. Earlier states and positions matched. Both local engines stopped. [Retain this row separately](CLEARANCE.md) and exclude it for all local comparisons. Even crediting the new method alone would leave it behind. No game record or guard was changed.

The matched replay verifies the recorded preparation and commands through the earlier of contact or recovery. Where the local engine stops on a miss, reissue any remaining public commands up to that boundary. At contact the recorded fork stops issuing movement while the tested fork can finish the drive. On the 180 settle reissues approach values agreed to 6e−12 and awards and contacts agreed across all three height variants. Exit measurements and landing coordinates sometimes differed after contact by up to 0.129 and 0.102 in their respective fields. Do not use this as a post-contact equality test.

[Forecast records](forecasts.json.gz) · [Matched starts](../../scripts/continual/rival_symmetry_match.py) · [Clearance replay](../../scripts/continual/rival_symmetry_guard.py) · [Analysis](../../scripts/continual/rival_symmetry_score.py)

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rival_symmetry.py) · [Tests](../../tests/test_rival_symmetry.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_symmetry_archive
taskset -c 0 .venv/bin/python -m scripts.continual.rival_symmetry_match original
taskset -c 0 .venv/bin/python -m scripts.continual.rival_symmetry_match high
taskset -c 0 .venv/bin/python -m scripts.continual.rival_symmetry_guard
taskset -c 0 .venv/bin/python -m scripts.continual.rival_symmetry_score
.venv/bin/python -m pytest -q tests/test_rival_symmetry.py
```
