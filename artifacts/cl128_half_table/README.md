# CL128 · Switch the requested half of the table

[Plan](PROTOCOL.md) · [Native outcomes](../../scripts/continual/half_table.py) · [Learners and scoring](../../scripts/continual/half_table_score.py) · [Records](results.json)

The controller issues one of five TT2051 strokes differing in wrist roll. After each trial the scoreboard reports whether the shot was legal and whether it landed on the requested half. Thus a legal miss tells the learner it reached the opposite half. The learner sees no landing coordinate. Store counts for each of these three outcomes per action. Value the two awards equally. Changing the goal reuses the counts immediately.

**Sharing outcomes helped relative to separate goal memories but missed the early threshold.** On the first block with a new target the means were 3.00 vs 2.00 on later inputs and 5.97 vs 5.00 on rapid inputs. Cold got 2.00 and 5.00. The required one extra hit was missed on rapid. Frozen and online were close. The two fixed actions chosen per goal in hindsight left substantial further room for choosing by arrival.

| Policy | Later legal / requested of 55 | Rapid legal / requested of 61 |
|---|---:|---:|
| Ordinary | 30 / 15 | 38 / 19 |
| Shared | 29.08 / 16.08 | 35.72 / 20.59 |
| Separate per goal | 26.47 / 13.86 | 36.44 / 19.38 |
| Cold | 28 / 14 | 37 / 18 |
| Reset on switch | 27 / 13.50 | 36 / 20 |
| Frozen after practice | 28.53 / 16.22 | 34.58 / 20.53 |
| Write legal only | 24.44 / 17.77 | 27.39 / 21.31 |
| Write illegal only | 26.62 / 13.31 | 32.94 / 16.47 |
| Best goal constants in hindsight | 26.50 / 21.50 | 35.50 / 26 |
| Target available per arrival | 34.50 / 30.50 | 38.50 / 36.50 |

The last row prioritizes the target and chooses ordinary if all choices miss it. Its legal count is not a maximum. See the records for every action, displacement, first shot, first five, each block, and robustness at both ±1 mm starting height shifts. Shared added 3.59 target hits and displaced 2.52 vs ordinary on later shots, +4.11 and −2.52 rapid. The first five of the opposite goal averaged 1.42 and 2.20 vs ordinary 1 and 2.

**Protocol.** Use the nominal stand at the archived onset, no body change. Reproduce all ordinary legal awards and both adjacent awards on baseline wins. Each intervention adds the opposite of the CL071 action index times .06 rad to the estimated roll before the learned motor generates commands. Use 87 earlier TT2052 arrivals for one-pass practice with one balanced random action per arrival and a single requested side. Then switch to opposite, original, opposite in blocks of entire launches. Evaluate the 55 later TT2052 and 61 rapid shots separately. No common launches across the three sets. Average both goal directions and 32 permutations of practice actions. The permutations reuse the same shots. The whole 203 × 5 × 3 potential outcome table took 96.01 worker CPU seconds and supports causal selection on individual archived arrivals. These tests hold later inputs fixed and cannot establish rally improvement.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Completed native shards are skipped
.venv/bin/python -m scripts.continual.half_table
.venv/bin/python -m scripts.continual.half_table_score
.venv/bin/python -m pytest -q tests/test_half_table.py
```
