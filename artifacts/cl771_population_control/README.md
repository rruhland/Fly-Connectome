# CL771 · Predicting the arm better did not improve low-rebound bouncing

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/population_control.cjs) · [Histories](../../scripts/continual/population_control.py) · [Verifier](../../scripts/continual/population_control_score.py) · [Scores](results.json)

**Stop this controller.** On sixteen paired starts, carrying [CL770](../cl770_response_population/README.md) gained two sequences through fourth and displaced one versus [reset](../cl769_reference_motion/README.md). The flexible count stayed at three. The gain vanished on removal of one release. Carry lost two second-third pairs without gaining any and reached the same number of active contacts. Its advantage over restarting from the table prior vanished when removing the strongest release too.

| Variant | Second | Pair | Through fourth, rigid / flex | Active | Open | Terminal near Ready |
|---|---:|---:|---:|---:|---:|---:|
| Carry | 15 | 11 | 5 / 3 | 37 | 2 | 4 |
| Table distribution per drop | 15 | 13 | 4 / 3 | 38 | 1 | 5 |
| Fixed table mean | 15 | 11 | 4 / 2 | 36 | 2 | 5 |
| Isotropic | 15 | 13 | 3 / 3 | 36 | 1 | 4 |
| Rotated | 15 | 12 | 4 / 3 | 40 | 2 | 2 |
| Cold then carry | 15 | 12 | 3 / 3 | 39 | 2 | 5 |
| Reset | 14 | 13 | 4 / 3 | 37 | 1 | 5 |

Carry produced 1, 1, 2, 0, 1, 0, 2 and 1 starts through fourth on successive drops in the two histories. Reset produced 0, 1, 1, 0, 1, 0, 2 and 2. After removing the initial offer of each history, both have seven. None reached 140–180 mm on any active strike. All offers activated. No unauthorized movement. Each drop ended at 2.000 seconds, with some live flights. No waiting-only or physical tests.

| Median motion except counts | Reads at limit | Reversals per moving s | Measured jerk per speed s⁻² | Post-expiry travel ° |
|---|---:|---:|---:|---:|
| Carry | 164 / 524 | 16.13 | 629 | 1.47 |
| Table | 158 / 518 | 16.56 | 650 | 1.14 |
| Fixed | 77 / 508 | 18.42 | 618 | 1.24 |
| Isotropic | 148 / 504 | 16.70 | 642 | 1.48 |
| Rotated | 166 / 536 | 17.01 | 639 | 1.63 |
| Cold | 133 / 521 | 16.64 | 639 | 1.33 |
| Reset | 142 / 523 | 16.11 | 648 | 1.52 |

At least one pitch reference reached ±34 counts on the counted reads. Each new variant changed movement before the third contact on all 16 starts relative to reset except cold, which matched both first drops. The reset implementation reproduced every original command and measured angle. The 96 new trajectories regenerated the observations on their own paths. The audit reissues saved packets, checks every command, all collisions, memory and stop behavior. Reloading the previous offer's statistics from disk in a fresh process reproduces the second flexible carry run.

The actor replaces only the weights used in the CL761 direct pitch readout. The original wrapper overwrote the logged weights with its parallel CL739 estimate. After correcting that diagnostic, reissue all 3,111 live readouts using the saved packets. Every other logged field, action, memory, collision and aggregate result remained identical. The published `readout.weights` are the actual population estimates. The same table-derived surface filters, activation, nominal geometry, settling and drift remain in every control. Cold and reset refer only to encoder learning. There is no evidence for promotion to the shared table learner.

Generation about 295.40 Python CPU seconds and verification 13.19 excluding Node. Use the CL770 environment and prior.

```sh
python -m scripts.continual.population_control
python -m scripts.continual.population_control_score
python -m pytest -q tests/test_population_control.py
```
