# CL102 · Useful information can still produce worse decisions than waiting

[Plan](PROTOCOL.md) · [Counterfactual replay](../../scripts/continual/grip_credit.py) · [Per-decision results](results.json)

**Waiting accounted for four of five extra returns in CL101's fault-only learner.** Compared with writing from both outcomes, it chose the within-game reset fallback on the second and third starts. Each scored two instead of zero. On two later starts the players chose opposite signs. One tied at zero and the other gained one. Fault-only had fewer correct directions overall.

For each decision that used an earlier stored direction, change only that direction at retrieval or wait for evidence by starting uncorrected. Use the alternative complete game on that same opening to measure the consequence. Keep the originally observed memory for the next query. The table shows net openings saved by keeping the observed direction. Negative means more opening losses than gains.

| Cold memory source | Queries | Both grip and camera changed | vs reversed sign | vs waiting |
|---|---:|---:|---:|---:|
| CL088 successful shot |11|0|+6|+2|
| CL088 mistake |4|0|+3|0|
| CL101 successful shot |8|5|+2|−1|
| CL101 mistake |7|4|+2|−1|

Both types of feedback had useful sign information under the reversal check in both panels. The gain disappeared against waiting on CL101. The fault-only policy itself saved two net openings vs waiting in CL088 and one in CL101 on queries where it had a measurement. Its ability to wait during acquisition mattered. This is a local diagnostic conditional on earlier decisions, with no independent replication across alternative paths.

**Order matters.** Replaying all 24 permutations of the first four starts, then allowing each policy to learn from its own selected games through the original later rounds, gave these means. Permutations reuse the same starts.

| Panel | Both | Wins | Faults | Reset |
|---|---:|---:|---:|---:|
| CL088 total / zeros |18.50 / 4.00|13.08 / 7.92|18.00 / 4.17|15 / 6|
| CL101 total / zeros |21.50 / 5.25|15.50 / 7.00|23.67 / 3.50|22 / 4|

**Action limit.** Picking the highest-scoring complete game in hindsight from reset and the two fixed directions gave median one, 24 total and three zeros on CL088. The same bound on CL101 was median two, 32 total and two zeros. This concerns only those three choices, with no bound on what a different motor or within-rally adaptation could achieve. Stop tuning the choice of opening correction. Cost .55 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.grip_credit
.venv/bin/python -m pytest -q tests/test_grip_credit.py
```
