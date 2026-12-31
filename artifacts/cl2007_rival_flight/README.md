# CL2007 · A late correction failed to save genuine misses

**No change to the player.** Camera readings about 10 controls before contact can still alter the hit. Learning the effect of two smooth five-axis changes gained two of 245 practice returns and failed to rescue any genuine loss in either later comparison.

The learner sees the latest optical packet, current and previous joint readings, the reference and the already prepared rates. A linear estimate of relative movement near contact uses the previously measured optical map. A ridge regression learns the direction of the expected miss. Paired movement outcomes teach an approximate correction. Once trained, it outputs continuous rates with no teacher, candidate rollout or access to the opponent's state. This is an acquired skill comparison. It does not measure within-game retention.

The [earlier study](../cl1987_rival_settle/README.md) supplies 49 wide poses. Translate the ball and the current lateral estimate together in four additional directions per pose. Apply 49 direct variations per case, including the unchanged action, for **12,005 simulated movements**. All variations begin identically through the new image. 227 cases admitted a legal return. With all examples of the query game removed, [practice](PRACTICE.md) picked the second target at 55% strength. It gained one natural case, from 45 to 46, and one translated case. Mean error on natural cases was 20.0 mm laterally and 7.1 mm vertically. One known table overlap already stopped the training reference. These labels used the isolated native contact evaluator.

| [Transfer](TRANSFER.md), legal / legal under both 1 mm changes | Original | Learned | Opposite direction | Old view |
|---|---:|---:|---:|---:|
| CL1993 settle, 32 | 26 / 26 | 26 / 26 | 27 / 24 | 25 / 25 |
| CL2000 next, 54 | 40 / 36 | 41 / 37 | 40 / 35 | 41 / 37 |

On the primary comparison no award changed. For the exploratory pressure arm the only gain, game 5 turn 7, came from avoiding an early clearance stop. Its original shot had already received the native award. Using the old estimate alone gave the same gain. Do not count it as a new return. These are different opportunities from partially overlapping games. The old-view diagnostic removes the latest spatial and velocity measurements but retains the trigger time. It is an approximate projection of the original cue, without retraining on that representation.

Measured jerk per speed moved from 1152 to 1153 s⁻² on the primary test and 1076 to 1064 s⁻² on pressure. No clearance certification follows from the short window. The 251.7 CPU seconds for saved panels exclude the short (~18 s) rehearsal and an input path conversion failure before evaluation.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rival_flight.py) · [Tests](../../tests/test_rival_flight.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_flight_practice
taskset -c 0 .venv/bin/python -m scripts.continual.rival_flight_pilot
taskset -c 0 .venv/bin/python -m scripts.continual.rival_flight_transfer settle
taskset -c 0 .venv/bin/python -m scripts.continual.rival_flight_transfer next
taskset -c 0 .venv/bin/python -m scripts.continual.rival_flight_score
.venv/bin/python -m pytest -q tests/test_rival_flight.py
```
