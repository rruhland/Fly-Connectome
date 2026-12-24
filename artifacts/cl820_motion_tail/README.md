# CL820 · Smoother references left the arm reversing more often

[Protocol](PROTOCOL.md) · [Joint update](../../scripts/continual/motion_tail.cjs) · [Generator](../../scripts/continual/motion_tail.py) · [Replay](../../scripts/continual/motion_tail_score.py) · [Results](results.json) · [Independent batch calculation](../../tests/test_motion_tail.py)

**Reject the action change.** The learned response gained two runs through fourth and lost one pair. Median target jerk per speed fell 7%. Measured jerk per speed, reversals and travel after permission expired increased. The longest sequence remained five over the same two seconds. This cannot establish smooth control or safe recovery.

## How movement enters the current action

The direct increment model in CL761 assumes independent changes at every exchange. Here fit the physical velocity response of each pitch joint from up to eight issued changes at a time. Use [CL818](../cl818_departure_clock/README.md) as the base, retaining its visual estimate, supervised return, within-offer adaptation and current pitch and speed demands.

For each joint, let D be the convolution of a change with the first difference of the velocity impulse response, including both edges. Include the full tail after the current deadline. Let a be the predicted velocity changes from already issued increments through rest, starting from the last observed encoder change. Use precision I + 4 DᵀD and information vector −4 Dᵀa on the increment distribution. The initial response makes an isolated increment contribute equally to the two terms. Condition the **current** increment on the five task outputs, pitch and speed under four response filters. Marginalize the other increments as in CL761. No future trajectory is selected or stored. Recompute at every update. Limits and joint quantization remain in effect.

The fixed comparator uses the initial kernel in the continuity term. The command comparator uses a unit impulse, the last issued change and precision .5 there. The other terms always use the learner's response. A separate full matrix calculation agreed on random histories with fractional deadlines. Zero precision reproduced the original readout.

| 24 follow-ups | Pairs / through fourth | Active / in band | Terminal near Ready | Speed °/s | Jerk per speed, target / actual s⁻² | Reversals per moving s | Post-expiry path ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL818 | 12 / 3 | 40 / 6 | 9 | 15.22 | 1333 / 672 | 15.33 | 1.42 |
| Learned tail | 11 / 5 | 41 / 7 | 8 | 15.66 | 1242 / 683 | 16.25 | 1.50 |
| Fixed response | 11 / 3 | 37 / 6 | 4 | 15.21 | 1339 / 694 | 14.55 | 1.37 |
| Command continuity | 11 / 4 | 40 / 6 | 6 | 15.22 | 1233 / 667 | 14.55 | 1.51 |

Gains through fourth came on 81416 and 81434 in separate histories with zero displacements. Of the new CL818 pairs, 81407 remained and 81421 was lost. Largest post-expiry path rose from 2.49° to 3.46° on 81406. All variants changed movement on all 23 activated releases versus carry, missed 81422, had no early or waiting action and retained 22 active seconds. Each had one open flight at cutoff. Motion columns are medians from all five joints at 30 Hz. Post-expiry path counts observed travel until the end of the available trace. [CL822](../cl822_fixed_receipts/README.md) uses the same 200 ms window across matched releases instead.

Use CL814 and CL818 records. Initial generation and replay used 301.46 Python CPU seconds excluding Node.

```sh
python -m scripts.continual.motion_tail
python -m scripts.continual.motion_tail_score
python -m pytest -q tests/test_motion_tail.py
```
