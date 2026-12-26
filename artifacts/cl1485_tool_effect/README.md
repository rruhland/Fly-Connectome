# CL1485 · Small remounts left few lost returns to recover

[Protocol](PROTOCOL.md) · [Evaluator](../../scripts/continual/tool_effect.py) · [Results](results.json) · [Tests](../../tests/test_impact_frame.py)

Keep the wider [CL1481](../cl1481_approach_width/README.md) direct readout and two delayed command intervals on 45 common approaches from 24 CL510 development games. Include all 24 first shots and each available next shot, with no later visual revision. From each archived nominal cue branch the simulator using a zero or ±.105 rad twist of the blade about the handle. Perturb only the requested roll displacement. Catching this change in geometry requires no score or hidden state in the player. Which offset would exactly cancel it is privileged diagnostic information.

| Blade rotation | No correction | Command −.105 | Command +.105 |
|---|---:|---:|---:|
| 0 | 43 / 40 | 42 / 38 | 41 / 36 |
| −.105 | 42 / 39 | 12 / 10 | 43 / 41 |
| +.105 | 41 / 36 | 43 / 40 | 8 / 4 |

Cells are legal / legal at all three tested heights out of 45. Height disturbances ±1 mm reuse commands with no advance information. All nine arms contacted on 44/45 at nominal height. For negative and positive rotation respectively, compensation rescued one and two returns, displaced zero, and gained zero and one after dropping the best launch. Paid openings went from 23 and 22 to 23 each. The original requirement was three net gains per sign. **Do not train this correction for table scoring.** Doubling an error can be very costly. In the positive case that changed 33 wins to failures. No claims about full games, the ready pose, shifts in another axis or the actual arm.

The regular zero-correction trial matched the CL1481 issued hashes, steps, contacts and height grades. Native callbacks and tape replay checked nominal branches. Each world starts from the same earlier cue state, which rules out any earlier mounting effects. See [CL1486](../cl1486_impact_frame/README.md) for an independent observation question.

In a disposable checkout with CL907 native dependencies and CL1475 inputs, remove only generated CL1485 JSON files before regenerating. Use one numerical thread. Recorded CPU 124.46 s including spawned compiler work.

```sh
for slot in 0 1 2; do python -m scripts.continual.tool_effect "$slot"; done
python -m scripts.continual.tool_effect
python -m scripts.continual.portable_trial_pins
```
