# CL943 · The same action preference lost to a constant on the newer motor

[Protocol](PROTOCOL.md) · [Native controls](../../scripts/continual/timing_transfer.py) · [Scoring](../../scripts/continual/timing_transfer_score.py) · [Results](results.json) · [Tests](../../tests/test_response_credit.py)

All 137 CL914 cue states, four simulated bodies per input. Use the movement already acquired in CL908, with CL914's original forecast revision. After six joint commands ramp clock progress over eight cycles to advance zero through three ticks. Preserve the command bounds. Verify all original stock outcomes, all 548 shared encoder prefixes and retest nominal wins at ±1 mm. The simulated drive conditions in order are stock, 80%, stock with two cycles of delay and 80% with two cycles. Changes take effect at the cue. These are repeated matched interventions with the original preceding movement and perception history.

| Rule | Separate streams legal / stable | Switched legal / stable | Mean variation, switched |
|---|---:|---:|---:|
| No change | 340 / 287 | 340 / 287 | 3.36 |
| One cycle | 358 / 317 | 358 / 317 | 3.74 |
| Two cycles | 358 / 324 | 358 / 324 | 4.12 |
| Three cycles | 353 / 310 | 353 / 310 | 4.45 |
| CL235 rule | 340 / 286 | 340 / 286 | 3.44 |
| CL942 fixed | 355 / 311 | 355 / 311 | 3.65 |
| CL942 carry | 355 / 311 | 356 / 313 | 3.61 |
| CL942 reset each launch | 355 / 311 | 355 / 311 | 3.64 |
| CL942 cold | 355 / 309 | 354 / 310 | 3.65 |
| Shuffled practice | 356 / 317 | 358 / 318 | 3.76 |

Switched results reassign the same outcomes over four rotations changing every four launches. CL942 carry retained all 113 nominal stock wins, scored 79 on weaker drive, 102 on delayed stock and 62 on both. It lost to constant and scrambled practice on aggregate. One-step correction learned with another motor appears too small on delayed stock where advancing three gave 108 legal returns. [CL944](../cl944_phase_memory/README.md) estimates delay directly.

Run `python -m scripts.continual.native_batch timing_transfer 0 1 2 3` then `python -m scripts.continual.timing_transfer_score`. Recorded CPU 133.80 s.
