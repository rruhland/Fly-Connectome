# CL089 · Earlier targets helped contacts more often than complete misses

[Protocol](PROTOCOL.md) · [Event replay](../../scripts/continual/switched_capture.py) · [Practice](../../scripts/continual/switched_access.py) · [Audit](../../scripts/continual/switched_access_score.py) · [Results](results.json)

**A teacher found nine additional shallow replies with a reliable earlier movement, five in CL087 and four in CL088.** An earlier target was at least one control tick before the original contact or nearest approach. Seven additions had an actual contact at least one tick earlier using some successful early or other plan, measured against the original contact or approach. See the achieved-time results separately. Only two originally untouched balls had reliable earlier solutions.

| Reliable at all nine heights | Inputs | Original | Earlier | Within one tick | Later | Any teacher |
|---|---:|---:|---:|---:|---:|---:|
| CL087 shallow | 15 | 2 | 7 | 6 | 1 | 9 |
| CL088 shallow | 14 | 2 | 5 | 4 | 1 | 6 |
| Shallow combined | 29 | 4 | 12 | 10 | 2 | 15 |
| Deep combined | 13 | 8 | 10 | 9 | 5 | 11 |
| Both | 42 | 12 | 22 | 19 | 7 | 26 |

Each teacher column counts arrivals with at least one successful movement, chosen in hindsight. Windows overlap. The nine additions and one displaced win compare earlier targets with the four reliable shallow originals. On the nominal shallow shots the comparison was 15 vs nine, seven gains and one loss. The endpoint-only check credited 13 shallow shots within one tick, dropping to ten with intermediate shifts. Successful earlier alternatives exist, but the near-time alternatives also matter. The diagnostic used actual future flight, known attachment geometry and native labels. None was passed to a player.

**The failure pattern depends on height.** The original arm earned 18 of 42. All 13 complete misses occurred on shallow replies, alongside one fixture collision. On the six high misses, the ball passed a median 134 mm above the racket center at closest approach. Six of seven lower misses passed below, with median signed error −107 mm over those seven. Height groups use the public forecast at −1.53 m and threshold 1.04 m. The other ten failures touched the blade. Seven departed without positive forward speed and three went forward illegally. No conclusion about physical impossibility follows from missing teacher options.

**Replay correction.** The independent full-game replay reproduced all events and placements. An initial short trial evaluator lost one known win after the 32-command tape. The recorded contact occurred at 32.625 ticks. The revised evaluator explicitly holds with zero commands through tick 72 using the TT1432 mechanism, matching the longest observed stroke window. All cases were run again. All contact flags, contact times and awards matched, with maximum component error below 1.4e−11 m/s on the 18 legal departure velocities. This correction concerns the practice harness only. The original games and their counts stand. Older short trials with very late impacts warrant verification before reuse.

**Method.** All 23 earned replies in CL087 carry and 19 in CL088 cold were retained. The CL076 practice search used a 6 mm neck extension and the physical roll offset in the learned TT1065 arm. Maximum static error 4.30 mm and .003° at the sampled initial poses. Up to 16 choices per time group. Nominal wins were checked at both 1 mm offsets and endpoint survivors on the six interior offsets spaced by .25 mm. Failures on the endpoints cannot pass all nine. The tested mask distinguishes missing checks from failures. Across 703 nominal actions there were 2,427 native assessments. Recorded CPU seconds were 212.70 for capture and 153.47 for the final screens. Worker timings exclude shared startup, external compilation and the superseded short evaluation.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional regeneration changes timing metadata. Repeat for each panel 0..1 and slot 0..3
# .venv/bin/python -m scripts.continual.switched_capture 0 0
# .venv/bin/python -m scripts.continual.switched_access 0 0
.venv/bin/python -m scripts.continual.switched_access_score
.venv/bin/python -m pytest -q tests/test_switched_access.py
```
