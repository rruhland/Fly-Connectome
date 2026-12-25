# CL1087 · The first write preserved most available lift on short flights

[Protocol](PROTOCOL.md) · [Offline analysis](../../scripts/continual/first_write_frontier.py) · [Tests](../../tests/test_first_write_frontier.py) · [Results](results.json)

**Keep the opening command as a control.** On all eight .53 openings with [CL1083](../cl1083_ball_law/README.md) mean recall, at least one joint requested more than eight counts before rounding. Yet freeing the first command added just 0.8 mm/s at the predicted deadline in the median paired comparison. Holding the previous reference one exchange cost 17.2 mm/s. Neither .53 nor .61 passed the screen for replacing the first action.

## Public forecasts

Freeze the first pitch readout. Maximize the minimum upward speed across the four CL758 tool filters while keeping pitch within 1° of the opening aim. Each column permits a different continuation after the first increment. Free allows any bounded first increment. Issued fixes the actual first increment. Hold forces zero for one exchange. Speeds are median ceilings in mm/s. Differences are medians of paired differences. Each player had six denied starts on the same 32 releases.

| Player | Rebound | Openings | Free | Issued | Hold | Free minus issued | Issued minus hold |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean | .45 | 5 | 156 | 155 | 131 | 2.2 | 17.7 |
| Mean | .53 | 8 | 141 | 141 | 125 | 0.8 | 17.2 |
| Mean | .61 | 6 | 130 | 123 | 116 | 7.0 | 10.9 |
| Mean | .69 | 7 | 161 | 160 | 143 | 2.7 | 21.8 |
| [Local](../cl1082_short_desk/README.md) | .45 | 5 | 228 | 224 | 188 | 4.3 | 36.1 |
| Local | .53 | 8 | 255 | 247 | 212 | 8.1 | 36.1 |
| Local | .61 | 6 | 214 | 210 | 175 | 4.6 | 34.6 |
| Local | .69 | 7 | 242 | 235 | 201 | 6.7 | 34.4 |

Removing the pitch requirement raised mean recall's free ceiling to 184 at .53 and 170 at .61. Averaging filters gave 174 and 161 with pitch preserved. Requiring one movement to cover the forecast and both adjacent exchanges lowered the ceilings to 69 and 63. With second differences limited to eight counts, the .61 median paired cost of fixing the issued command rose to 29 mm/s. One .53 issued case became infeasible. Aiming for smoothness changes the trade-off.

## Evaluator only

Compare with the [CL1084](../cl1084_short_energy/README.md) minimum for the recorded second impact. At .53 mean recall cleared that speed in 1/8 public forecasts and local in 4/8. At actual time both fell to 0/8 even with free first command. At .61 respective counts were 1/6 and 6/6 at forecast, 2/6 and 4/6 at actual time. Both players cleared 0/5 at .45 and 7/7 at .69 on both clocks. Fixing the issued command preserved every one of these classifications.

**A model ceiling cannot rule out a strike.** Mean recall actually succeeded on 108013 at .61 despite a free ceiling of 166 vs 214 required at recorded time. Its recorded continuation fell 1.77° below the opening aim in the model. Predicted speed averaged across filters on the recorded commands missed actual speed by 51 mm/s on average at .53 and 22 at .61. Earlier preparation and a more accurate description of the pitch needed during the strike merit investigation before treating saturation as decisive.

Reconstructed all 52 pending predictions and unconstrained first increments. The linear programs use continuous counts with absolute and local position limits of ±34 and changes of ±8. Only scalar bounds are retained. No simulator reruns, changes to the player, new starts or hardware tests. Main analysis 3.35 CPU seconds on one thread.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scripts.continual.first_write_frontier
python -m pytest -q tests/test_first_write_frontier.py
```
