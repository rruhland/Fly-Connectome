# TT1310 · Changing the height read by the direct player

**Keep the original readout.** The arm touched 19 of the 20 fast shots it lost in [TT1280](../tt1280_speed_practice/README.md). On 16 of these, the ball left rising faster than 4 m/s with less than 2.5 m/s forward velocity. Four legal returns also met that description. Could the controller recover by reading a slightly higher ball during the swing?

After inspecting outcomes, select all shots with public height below 0.94 m at control six and an incoming reading. This selected 19 faults and 11 wins. Change only the apparent height on the indicated incoming observations. Retain each subsequent optical reading and recompute joint feedback and the finish with [TT1106](../tt1106_causal_preparation/README.md). Keep all 14 unselected results.

| Height change | Controls | Legal of 44 | Saved | Lost |
|---|---|---:|---:|---:|
| Original | — | 24 | 0 | 0 |
| +30 mm | 6–10 | 20 | 2 | 6 |
| −30 mm | 6–10 | 20 | 0 | 4 |
| +15 mm | 6–10 | 20 | 0 | 4 |
| +30 mm | 6–9 | 19 | 0 | 5 |
| +30 mm | 10 | 24 | 2 | 2 |

The full shift raised forward departure speed in 17 of 29 paired contacts, with a median increase of 0.13 m/s. Shifting only the final observation saved two TT1189 failures but lost one win each on TT1187 and TT1251. At most four distinct failures had a winning variation. Stop this intervention. [TT1311](../tt1311_forward_gap/README.md) examines why redirecting the departure may be insufficient.

All original actions during the recorded movement, all 44 original awards and the 43 original separation velocities were checked. These are historical single-response rehearsals with archived vision and an isolated training referee. The 44 shots share 17 launches and one repeated public prefix. No live continuation or online improvement was tested.

[Protocol](protocol.json) · [Per-shot results](summary.json) · [Runner](../../scripts/experimental/tt1310_height_readout.py) · [Checks](../../tests/test_tt1310_height_readout.py)

From the repository root with the supplied protocol and core 1 available, run

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m scripts.experimental.tt1310_height_readout run 1
.venv/bin/python -m pytest -q tests/test_tt1310_height_readout.py
```
