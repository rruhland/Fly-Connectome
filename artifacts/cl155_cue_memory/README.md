# CL155 · Practice transferred, extra updates broke even

[Protocol](PROTOCOL.md) · [Policy](../../scripts/continual/cue_memory.py) · [Scorer](../../scripts/continual/cue_memory_score.py) · [Results](results.json)

Learn a local score for each combination and for the existing CL151 decision rule, using the estimated onset forecast available at the first public cue. Practice on every pair in the opposite CL154 roster, 324 attempts before A or 603 before B. At evaluation, reveal only the chosen policy's nominal public award to the learner. Test stability separately using the same actions at both ±1 mm offsets.

| Policy | A legal / 67 | A stable | B legal / 36 | B stable |
|---|---:|---:|---:|---:|
| CL151 rule | 34 | 26 | 15 | 13 |
| Nearest practice | 38 | 29 | 17 | 15 |
| Frozen after practice | 38 | 30 | 21 | 16 |
| Online | 39 | 29 | 20 | 16 |
| Online wins only | 39 | 31 | 20 | 16 |
| Online failures only | 39 | 30 | 20 | 16 |
| Reset per launch | 38 | 30 | 21 | 16 |
| Cold | 36 | 26 | 11 | 10 |
| Forced exploration frozen | 33 | 24 | 19 | 15 |
| Forced exploration online | 34 | 24 | 19 | 15 |
| Forced exploration cold | 28 | 18 | 16 | 13 |

Online gained seven and lost two vs CL151 in A, gained five and lost none in B. First five were 1 and 3 vs 1 and 2. With matched forced choices every eight inputs the practiced learner still outperformed cold. Both feedback ablations tied online on nominal totals. Skipping each write changed **zero next choices across 101 probes**. Retesting prior practice after transfer fell 24 → 23 and 44 → 43. There is evidence for a useful learned initial choice and no convincing incremental benefit. These are known development arrivals with reciprocal reuse and fixed optical histories. The exercise took .28 CPU seconds including integrity checks. Check generalization on separate launches before live integration.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.cue_memory_score
.venv/bin/python -m pytest -q tests/test_cue_memory.py
```
