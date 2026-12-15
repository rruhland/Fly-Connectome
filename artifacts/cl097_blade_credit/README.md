# CL097 · Feedback changed one decision relative to frozen

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/blade_credit.py) · [Recorded and shuffled results](results.json)

**Retain the movement comparison for a fresh test. No evidence of a reliable online advantage.** Hold the original optical forecast and both direct joint movements fixed on each [CL096](../cl096_blade_prediction/README.md) input. Update the height predictor only after choosing an ordinary stroke. The single-frame online rule reproduced every CL096 prediction and decision. Freezing after the 41 practice observations or resetting at each opening changed only #10, while starting cold changed only #8. Neither switch yielded a difference across all nine checks.

| Blade learning | Height MAE in mm | High strokes | Legal | All nine | Mean legal across orders | Mean all nine |
|---|---:|---:|---:|---:|---:|---:|
| Online |26.99|14|20|14|19.74|14.00|
| Frozen |27.94|13|19|14|19.00|14.00|
| Cold |44.34|15|20|14|20.00|13.96|
| Wins |27.02|14|20|14|19.64|14.00|
| Faults |27.22|13|19|14|19.70|14.00|
| Reset |27.66|13|19|14|19.00|14.00|

Score height against the observed ordinary blade position even when another movement was chosen. Only the chosen ordinary labels are accessible for updates. The 128 permutations preserve whole opening blocks within each panel. They measure order sensitivity of the same 42 historical inputs, with no additional independent games. Online changed fewer than one decision on average vs frozen. #10 crossed the 76 mm boundary at 81.86 mm online vs 73.90 frozen, 74.09 reset, 82.48 wins and 75.81 faults. Cold already predicted 100.72 mm.

**Sensitivity to one calibration observation.** Practice #23 on CL064 contacted the blade at tick 21.5 before the observed crossing at 22.36. That public trajectory includes a deflection. All 42 scored ordinary crossings finish sampling before approach. Removing this practice record diagnostically gave 20 legal and 14 reliable returns for every row of the table. The CL095 online ball height error was 23.90 mm overall and 27.48 / 19.56 by panel. Keep future deployments free of simulator-based sample filtering. This check costs 1.35 CPU seconds with the permutations and uses previously scored native actions.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.blade_credit
.venv/bin/python -m pytest -q tests/test_blade_credit.py
```
