# CL1942 · Early joint memory changed the next start more often than the outcome

**No extra nominal lifts over reset on any of four switch tests.** Across those four tests, memory changed 10–14 of the next starts during the first four command intervals per panel. On the original arm, 15 command histories changed, 13 early. On the delayed arm 13 histories changed, eight early, with median peak early difference of one count among changed movements. No pairs.

[Practice](../../scripts/continual/opening_memory_fit.py) · [Fit](fit.json.gz) · [Reissue](../../scripts/continual/opening_memory_score.py) · [Paired changes](change.json.gz) · [Comparison code](../../scripts/continual/opening_memory_change.py)

Use travel measured at the third read relative to the first two issued changes. Retain each joint response and the common average. Learn their influence on smooth rates with the current public forecast. The original within-drop observer remains available. Practice on 16 earlier CL1902 histories under original and Desk 41–50 fitted dynamics. Reissue on the 24 CL1939 offers, including one nonactivation. Keep the settled preparation, optics, expiry and nonpitch commands. The changing arm affects subsequent pitches and collisions. The wave is a speculative response to a stop or reversal.

| Response with wave | Broad | Carry | Reset | Reverse | First lesson | Within-drop frozen | Carry floor / high / high floor |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 17 | 17 | 17 | 17 | 17 | 17 | 15 / 15 / 15 |
| Pooled | 12 | 12 | 12 | 11 | 12 | 11 | 9 / 8 / 8 |
| Signed | 11 | 11 | 11 | 11 | 12 | 11 | 10 / 9 / 8 |
| Delayed | 9 | 9 | 9 | 9 | 9 | 9 | 8 / 8 / 6 |
| Earlier | 11 | 13 | 13 | 12 | 13 | 12 | 11 / 9 / 9 |
| Signed → delayed → signed | 10 | 10 | 10 | 10 | 10 | 10 | 9 / 9 / 8 |
| Signed → earlier → signed | 11 | 12 | 12 | 12 | 12 | 11 | 10 / 9 / 8 |

A powered lift follows the passive rebound and needs upward blade speed >50 mm/s and at least 45 mm rise. High uses 50 mm. Floor sums minima over 13 offsets spanning ±10 ms. The changes apply on drops four and five. Without the wave, the three gains over reset came on pooled, signed and earlier, one each. None added a 50 mm lift or survived best-setup omission. Both switches tied reset.

Measured rapid turns on original were 9 vs 10 reset, speed 20.81 vs 20.71°/s and jerk per speed 436 vs 437. On delayed the normalized jerk rose from 476 to 478. Use `omit_setup` for four groups of six. Legacy `groups` and `omit` use an older grouping by material and fours. `first` and `modified` compare with the archived rehearsal recording. Use the paired changes to measure the effect of memory.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/opening_memory.py) · [Tests](../../tests/test_opening_memory.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.opening_memory_fit
.venv/bin/python -m scripts.continual.opening_memory_score
.venv/bin/python -m scripts.continual.opening_memory_change
.venv/bin/python -m pytest -q tests/test_opening_memory.py
```
