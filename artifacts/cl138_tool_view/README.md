# CL138 · The optical pose transfers, the handle measurement fails

[Protocol](PROTOCOL.md) · [RGB rule](../../scripts/continual/tool_view.py) · [Optical audit](../../scripts/continual/tool_view_score.py) · [Results](results.json)

**Stop the proximity rule.** Rebuilt all 16 CL087 launch frames and four CL086 first-drop frames byte for byte. On the drop frames the red silhouette identified the blade exactly. The largest brown region also touched its boundary. Adding this requirement still produced zero handle pixels among 4,236 to 4,284 selected pixels, although the handle had 1,903 to 1,924 visible pixels. The same rule worked on the table images. The drop scenes contain floor directly behind the racket. Visual adjacency alone cannot recover the physical attachment. Object IDs only entered the evaluator after selection.

Both cameras have a 384 × 288 image and 124° vertical field of view. The measured drop aperture in gripper coordinates matched the table optical center (6, 54, −35) mm within 1e−8 mm. Axis elements agreed to 1e−8. Both assemblies use a 98 mm blade offset with matched handle and blade dimensions. The table camera is a passive optical substitution with mount geometry hidden except the foot. The drop has an actual simulated compact camera, changed physics and a different fixture. The rendered gripper and jaw occupy 7,713 and 6,043 pixels respectively. This verifies optical correspondence only. The user's physical bracket and racket still require measurement.

| Direction lookup from 14 CL087 observations | CL088 rotated | CL101 rotated and displaced | CL086 first drop |
|---|---:|---:|---:|
| Near blade | 16/16 | 15/16 | 1/4 |
| Largest region | 16/16 | 15/16 | 1/4 |
| Blade axis | 16/16 | 12/16 | 4/4 |
| Blade angular area | 16/16 | 12/16 | 4/4 |
| Last direction | 8/16 | 8/16 | 2/4 |
| Reversed near blade | 0/16 | 1/16 | 3/4 |
| Near blade, wins or faults alone | 16/16 | 15/16 | 1/4 |

Use the first measured direction per game, then hold memory fixed on the new panels. The source twists were ±.10 and ±.14 rad, the drop twists ±.08 and ±.16 rad. The second CL086 drop matched the existing 18-flight command tape. The others have no measured outcome for the selected command. Neither simple blade-only result constitutes a new drop or demonstrates learning while bouncing. The first audit attempt requested the old mounted renderer. Using the actual active fixture renderer recovered the masks. Completed audit took 16.40 CPU seconds.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.tool_view_score
.venv/bin/python -m pytest -q tests/test_tool_view.py
```
