# CL1986 · Optical learning helps in play, but the high preparation still stalls

**The high player earned 42 more returns than the same motor with optical calibration frozen.** Seven games got longer, one got shorter, and removing the largest improvement left a gain of 28. The median increased by half a return. On 13 launches the first changed command followed an optical revision. On equal incoming shots that saved four and displaced none. This isolates updating during the campaign. It does not distinguish earlier games from learning within the current game.

| Locked arm on 24 fresh starts | Above 2 | ≥10 | Total | Median | Lower quartile | Best | Zero | Replies |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary with online calibration | 18 | 5 | 139 | 4.5 | 2.75 | 22 | 0 | 139/139 |
| High with online calibration | 18 | 7 | 149 | 4.5 | 2.75 | 16 | 0 | 149/149 |
| Same high movement, calibration fixed | 15 | 1 | 107 | 4 | 2 | 18 | 0 | 107/107 |

The incremental movement by itself had weaker evidence. Compared with ordinary, high lengthened eight games and shortened six, gaining ten overall but losing five without its strongest change. The first divergence came from preparation in 18 games and prior calibration in four. On identical arrivals, two direct saves and one loss. High held 85/102 ordinary follow-ups. They account for 17 of its 24 endings. All three arms met the immediate failure and reply targets on this panel. None approached median 30.

Across later incoming balls for high, lateral positions covered −.379 to +.483 m and pace 2.32–5.38 m/s. Multi-variable changes numbered 106/121/82 in table order. Alternative placements occurred 0/1/2 times. See [CL1967](../cl1967_rally_span/README.md) for limitations of the opponent's variety. Measured rapid turns were 3.54/3.37/3.34 per second. Absolute jerk was 1066/1116/1090 rad/s³ and jerk per speed 957/960/981 s⁻². The overhead RGB observation runs in addition to the earlier assisted optical tracker. High's p99 processing time including simulated rendering was 69.7 ms, above the 60 Hz budget. This is a native physics comparison, with no evidence of real-time hardware operation.

[Controller lock](lock.json) · [New draws and exclusions](../tt2434_cl1986_roster/allocation.json) · [Ordinary replay](original.json) · [High replay](high.json) · [Frozen replay](frozen.json) · [Verification code](../../scripts/continual/rival_random_witness.py)

All public actions reissued. The independent court reproduced the launches, contacts, legal scores, observed joints and all 816 requested extra views, and saved read-only diagnostics at recovery and decision times. No missing projections. The successful campaigns emitted EGL cleanup warnings at process exit. Reuse the committed allocation, lock and sources for reproduction. Do not allocate over a populated checkout. The launches are development examples for later work.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rival_random.py) · [Tests](../../tests/test_rival_random.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_random original
taskset -c 0 .venv/bin/python -m scripts.continual.rival_random_witness original
taskset -c 0 .venv/bin/python -m scripts.continual.rival_random high
taskset -c 0 .venv/bin/python -m scripts.continual.rival_random_witness high
taskset -c 0 .venv/bin/python -m scripts.continual.rival_random frozen
taskset -c 0 .venv/bin/python -m scripts.continual.rival_random_witness frozen
taskset -c 0 .venv/bin/python -m scripts.continual.rival_random_score
.venv/bin/python -m pytest -q tests/test_rival_random.py
```
