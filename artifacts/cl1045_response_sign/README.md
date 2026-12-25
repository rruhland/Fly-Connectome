# CL1045 · Asking for more lift sometimes reduces it

[Protocol](PROTOCOL.md) · [Reconstruction](../../scripts/continual/response_sign.py) · [Results](results.json)

**The reversal occurred on all three lost pairs and seven retained pairs.** An independent review found it on the three displaced cases. At each readout of CL1041, reconstruct what the original motor would ask for on the same history. Compare the change in predicted mean speed with all implied changes bounded to eight counts. Separately compare just the current change after rounding, relative and absolute travel limits. The original controller re-evaluates at each tick. The implied sequence is an accounting device.

| Third forecast with 2–5 ticks left | Reads | Requested increase | Reversed with rate limit | Current change negative | Both |
|---|---:|---:|---:|---:|---:|
| Own lesson | 115 | 69 | 26 | 30 | 22 |
| Rotated lesson | 115 | 45 | 14 | 21 | 13 |

Across all 1,320 later local readouts, 617 received an increase, 55 reversed in both comparisons over 17 drops. The first action contribution on those 55 was negative even using the learned impulse at the forecast time and a tick either side. There is no claim the held movement would have succeeded. This is a mismatch in the controller and a poor failure classifier. [CL1048](../cl1048_positive_credit/README.md) tests a direct correction.

Run `python -m scripts.continual.response_sign`. 2.57 Python CPU seconds.
