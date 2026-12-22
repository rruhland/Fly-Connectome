# Control 07 · Simulated follower profile

[Protocol](PROTOCOL.md) · [Development](dev.json) · [Nominal](nominal.json) ·
[Load](load.json) · [Driver](../../../scripts/bouncing/profile_score.py)

Four new drops per panel, up to six seconds each. Everything runs in memory.
The same verified Sandbox readback and reference conversion used by the
attended measurement tool are in the loop. The actuator after the register
is a **proxy**. It assumes continuous braking on retarget, instantaneous
communications and 100 encoder ticks/s² per raw acceleration unit. It omits
transport latency, real torque limits, firmware behavior and other losses.
There is no evidence the physical arm reaches these profiles.

| Policy and simulated setting | Nominal | Load | First 1.5 s combined | Mean absolute height error, mm | 12–20 cm rises |
| --- | ---: | ---: | ---: | ---: | ---: |
| Passive | 13 | 14 | 27 | 52.6 | 10 |
| CL694 | 16 | 14 | 28 | 62.6 | 7 |
| Frozen Goal inverse | 16 | 13 | 28 | 61.7 | 7 |
| Acknowledged inverse | 17 | 14 | 29 | 65.8 | 7 |
| Incorrect action pairing | 16 | 14 | 29 | 63.4 | 7 |
| Cold inverse | 21 | 15 | 32 | 62.8 | 9 |
| Frozen, slower | 16 | 13 | 28 | 61.7 | 7 |
| Frozen, faster | 67 | 36 | 25 | 36.5 | 66 |
| Frozen, direct rounded | 63 | 59 | 28 | 32.4 | 82 |

The last column is a descriptive count added after scoring. The rest use the
original qualified rise and 16 cm objective. The 35°/s, 5 demo setting applies
except where shown. The slower setting uses 10°/s, 5. The faster setting
uses 180°/s, 100. Demo vs slower gave identical counts on every seed. Median
across drops of the 95th percentile maximum joint gap was 2.37° for frozen,
1.46° for acknowledged, .69° faster, .35° direct. One faster policy expired
on the loaded panel at tick 230. Zero increments followed expiry.

Acknowledged learning improved counts over freezing on two drops and tied
six. Cold scored higher overall. The faster profile beat default frozen on
all eight held drops but lost on development seed 467 (one vs five). The
loaded panel exposed a cost of the profile relative to direct targets.
Separate speed from acceleration and measure real response before treating
any setting as usable. No changes to physical controller parameters.

Run on Windows with the project environment, MuJoCo GLFW, and sibling
SO-101-Sandbox test fixture (tested at b5d7045). No serial connection.

```powershell
$env:MUJOCO_GL = 'glfw'
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python -m scripts.bouncing.profile_score dev nominal load
.\.venv\Scripts\python -m pytest -q tests/test_bounce_profile.py
```
