# CL249 · Wrist remounting confuses the tool memory

[Protocol](PROTOCOL.md) · [Render](../../scripts/continual/context_views.py) · [Shape measures](../../scripts/continual/blade_shape.py) · [Scoring](../../scripts/continual/context_view_score.py) · [Results](results.json)

For each of 28 launches use one unannounced camera pose across its cues, with rotation-vector components up to ±5°, ±5°, ±10° and optionally a displacement along the lens axis up to ±6 mm. All three tool geometries see the same sequence of camera changes. The virtual board stays fixed to the gripper during a launch. The two external ball cameras remain unchanged. All 186 original red blade masks reproduced. No missing blade observations.

| Wrist cue | Actual changes detected / 16 | False changes | Legal across both reversal orders A / B | Final block A / B |
|---|---:|---:|---:|---:|
| Original mount, pixels | 16 | 0 | 52 / 29 | 13 / 7 |
| Tilt, pixels | 16 | 66 | 52 / 27 | 13 / 6 |
| Tilt, solid angle | 14 | 10 | 51 / 29 | 13 / 7 |
| Tilt, aspect ratio | 0 | 0 | 39 / 22 | 9 / 4 |
| Tilt and displacement, pixels | 11 | 130 | 35 / 20 | 10 / 3 |
| Tilt and displacement, solid angle | 14 | 142 | 43 / 21 | 12 / 5 |
| Tilt and displacement, aspect ratio | 7 | 42 | 45 / 25 | 9 / 5 |
| No wrist | 0 | 0 | 39 / 22 | 9 / 4 |

Change counts span all seven schedules per panel, with 404 unchanged transitions and 16 actual changes across both panels. Different schedules share inputs. Reversal scores use the two orders that return to the first twist.

**No representation passed.** The solid angle measurement made the same decisions by aggregate score with and without camera rotation, but missed two changes even in the original pose. It was very sensitive to displacement. Under both changes raw area lost six returns relative to ignoring the wrist altogether. On those same poses forgetting old appearances on every detected change scored 42 and 23, compared to 35 and 20 with pixel-area recall. The next test uses the visible gripper edges as a reference for the blade.

Run `python -m scripts.continual.context_views 0`, repeat with 1 and 2, then `python -m scripts.continual.context_view_score` under CL161 settings. Rendering and scoring took 34.94 CPU seconds.
