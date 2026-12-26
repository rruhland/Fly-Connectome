# CL1243 · Reusing the response learned during bouncing

[Protocol](PROTOCOL.md) · [Readout](../../scripts/continual/smooth_revisit.py) · [Results](results.json) · [Tests](../../tests/test_smooth_revisit.py)

Take the learned pitch response from each [CL1241](../cl1241_personal_start/README.md) mean-only history through eight drops. At rest, execute the same twelve scaled table references as [CL1075](../cl1075_table_reach/README.md) in each simulated installation. Use the whole known movement and hold the fit fixed per probe. The new readout learns a 15-tap filter to track a step in desired angle, penalizing squared third differences of commands with weight .1. Compare with the temporal center and [CL1076](../cl1076_inverse_response/README.md) impulse filter. Reference practice uses different commands from the original CL1238 player.

| Memory and filter | First six ° | All ° | Turns ° | Measured jerk / speed | Command jerk / speed |
|---|---:|---:|---:|---:|---:|
| After bouncing, center | .0774 | .0698 | .1305 | 476 | 548 |
| After bouncing, impulse | .0807 | .0704 | .1147 | 501 | 606 |
| After bouncing, step | .0782 | .0690 | .1121 | 488 | 532 |
| Preparation only, step | .0736 | .0804 | .0904 | 472 | 560 |
| Physical mean only, step | .0750 | .1169 | .1053 | 474 | 594 |
| Table prior alone, step | .1188 | .1262 | .2060 | 529 | 498 |
| Reference practice, step | .0813 | .0665 | .1468 | 500 | 555 |
| Swapped shoulder and elbow, step | .0826 | .1287 | .1363 | 488 | 513 |

**Mixed transfer.** Errors are absolute joint errors, jerk per speed in inverse seconds squared. Compared with the center after practice, turn error fell 14% with 2.5% higher measured jerk per speed and 2.9% lower command jerk per speed. Command travel rose from 4.50 to 5.04°, measured travel from 4.59 to 4.70°. Measured reversals rose from 2.23 to 2.29. Earlier table movements were more accurate overall with the acquired body than with the table prior alone. But compared to preparation alone the improvement came from the exchanged actuator order (.0231° gain). The native order was slightly worse (.0003°) and the pooled turn error was worse. The promotion check failed. No rally, hardware or full skill retention evidence.

Run `python -m scripts.continual.smooth_revisit`. Python and Node CPU 11.58 s.
