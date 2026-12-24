# CL873 · Ignoring differences between bodies cost three returns

[Protocol](PROTOCOL.md) · [Training](../../scripts/continual/equal_action.py) · [Score](../../scripts/continual/equal_action_score.py) · [State](state.json.gz) · [Results](results.json) · [Tests](../../tests/test_equal_action.py)

**Reject the proposed rule.** Making the initial table prediction insensitive to response differences under identical commands kept opening motion within limits but cost two returns each on starts three and eight, gaining just one on start six. Preserving the original prediction and changing the strength of later updates gained six returns over baseline with one displacement. This was a control on a familiar roster. [CL874](../cl874_precision_return/PROTOCOL.md) tests its specificity on other starts.

## What transferred

Replay each of the 28 [CL869](../cl869_rebound_power/README.md) command sequences, including waits and preparatory movements, across six simulated responses. Each produced 105 samples of three quantized joint positions. One stream reproduced each archived observation history. Hold commands fixed and measure how much joint position and velocity vary across responses at the start and end of a movement. Use only that variation to penalize changes in the inferred command. The contribution of each offer is an average over time, affected axes and response variants. Match by step at the native rates, with the same ten-count units as [CL858](../cl858_desk_return/README.md).

Shift cycles ending observations across the six responses, breaking the start to end pairing while preserving marginal variation. Isotropic spreads the same total penalty equally across the four body features. Precision preserves initial predictions by adding the paired penalty times the existing coefficients to the regression targets. All four keep learning across table starts.

## Eight complete native starts per arm

| Memory | Legal returns | Total | Median | Opening turns | Speed °/s | Jerk / speed s⁻² | Turns / moving s |
|---|---|---:|---:|---:|---:|---:|---:|
| CL858 baseline | 2 1 3 1 1 2 2 4 | 16 | 2 | 21 | 143.9 | 877 | 24.59 |
| Paired | 2 1 1 1 1 3 2 2 | 13 | 1.5 | 22 | 143.6 | 820 | 22.85 |
| Shift | 3 1 4 6 2 4 2 2 | 24 | 2.5 | 28 | 144.5 | 817 | 24.47 |
| Isotropic | 3 2 3 1 4 2 2 1 | 18 | 2 | 23 | 144.1 | 792 | 24.06 |
| Precision | 4 2 5 2 1 2 3 3 | 22 | 2.5 | 22 | 143.8 | 901 | 26.18 |

Motion uses measured joints over the first 500 ms from the request except for the last column covering whole games. Shift exceeded 23 opening turns. No immediate failures. The opponent returned 76 of 77 new legal shots. After a miss on the third shift game the score stayed at two through the serve. Two unusable feeds per arm added zero. Independent recount and native replay checked scoring, arm failures, events, commands, placements and history continuity.

Paired policy p99 0.35 ms, full loop p99 24.52 ms under parallel load. Recorded CPU 360.52 s excluding child Node simulation. Same assisted forecast, table memory, stroke direction, recovery and reused development games as CL858. No unassisted transfer, physical or qualification claim.

Run in a disposable copy with CL858 dependencies because the files include timing.

```sh
python -m scripts.continual.equal_action -1
python -m scripts.continual.native_batch equal_action 0 1 2 3
python -m scripts.continual.native_batch equal_action 4 5 6 7
python -m scripts.continual.equal_action_score
python -m pytest -q tests/test_equal_action.py
```
