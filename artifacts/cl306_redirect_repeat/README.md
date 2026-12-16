# CL306 · Redirection worked across the other 28 launches

[Protocol](PROTOCOL.md) · [Native trials](../../scripts/continual/redirect_repeat.py) · [Reissue](../../scripts/continual/redirect_repeat_score.py) · [Counts](results.json) · [CL305 pilot](../cl305_steering_time/README.md)

**The preselected late gravity intervention reached the requested half 143 times versus 65 for the original and 81 with twist correction alone.** It gained 80 requested halves and lost two against the original. Against twist correction alone it gained 69 and lost seven. Most of the increase in legal returns came from the twist correction. Redirection itself saved 13 legal returns and displaced nine compared with that control.

| Diagnostic | Legal | Correct half | Left / right | Stable correct half | Both directions / 112 |
|---|---:|---:|---:|---:|---:|
| Original | 130 | 65 | 28 / 37 | 46 | 0 |
| Late twist only | 162 | 81 | 49 / 32 | 58 | 0 |
| Late gravity | 166 | 143 | 71 / 72 | 100 | 58 |
| Late optical | 162 | 139 | 69 / 70 | 102 | 56 |
| Late constant | 160 | 118 | 67 / 51 | 97 | 38 |
| Early twist only | 162 | 81 | 52 / 29 | 60 | 0 |
| Early gravity | 160 | 150 | 72 / 78 | 111 | 70 |
| Early optical | 160 | 149 | 72 / 77 | 111 | 69 |
| Early constant | 125 | 107 | 56 / 51 | 70 | 44 |

Late gravity scored 63, 34 and 46 targets versus 29, 18 and 18 originally. Steering succeeded both ways on at least one mount on 19 of 28 launches. All four mounts worked both ways on ten launches. The 224 requests per row repeat launches with each of four wrist offsets and both targets. Stability also requires reaching the correct half in each of two replays with the initial ball height shifted ±1 mm. No extra credit for early timing or the more complex camera fit under the predeclared rules. Earlier steering increased paired coverage, at a cost to total legal returns. No changes to the test after the pilot.

The CL166 flight model was fitted again excluding **all 40** development launches. The four mount histories came from different launches. Pretraining, the approach, body readout, timing and matched history assignment are supplied. These are frozen assisted branches on existing arrivals, outside the deployed player. Each label is for one shot. They cannot establish live follow-through, real-time learning, task transfer of the whole movement or a fresh streak.

The audit regenerated the movements from public packets, the prior calibration and practice materials. The evaluator made 5,040 distinct within-case command and height comparisons. Nominal contact traces were checked again. Trials and optical fitting used 195.28 worker CPU seconds. In a scratch checkout with the CL161 environment run `python -m scripts.continual.redirect_repeat train`, then the same module with slots 0 to 3, then `python -m scripts.continual.redirect_repeat_score`.
