# CL1338 · Does the player need a better estimate of arm response?

[Protocol](PROTOCOL.md) · [Capture](../../scripts/continual/exchange_start.py) · [Analysis](../../scripts/continual/exchange_effect.py) · [Results](results.json)

**Giving the pitch motor the actual early response gained one net powered hit in 32 offers and no pairs.** This is a diagnostic with access to the evaluator. It tests the use of body knowledge by this motor. It cannot establish the value of a different controller.

Fork the [CL1336](../cl1336_changing_arm/README.md) initial-response sessions at activation. Three offers never activated. Reconstruct all earlier commands, changes of response and oscillations. Across 87 replay branches the largest discrepancy on 299 contacts was below 1.1e-13. Keep opening, first visual revision, pan, roll and expiry fixed. The readout using the observed initial response reproduces the original pitch commands through its active interval. Holding its final pitch commands afterwards scored the same 31 powered hits and nine consecutive pairs as the full motion. Powered hits require upward paddle speed over 50 mm/s and at least 45 mm rise, starting at contact two.

Feed the readout the actual early response (.96 and .04 interpolation between adjacent step samples). Two new hits during the change, one lost earlier, 32 hits and nine pairs. Crossing the true shoulder and elbow values gave 21 and seven. Getting the joints roughly right matters. Precision alone has small net value here.

| Effects undone during offers 4–6 | Powered hits | Pairs |
|---|---:|---:|
| None | 5 | 1 |
| Arm | 8 | 1 |
| Grip | 6 | 0 |
| Spin | 9 | 2 |
| Arm and spin | 11 | 2 |
| Arm and grip | 6 | 0 |
| Grip and spin | 2 | 0 |
| All three | 2 | 0 |

These 11 activated histories retain the prepared wrist posture and original commands throughout. The arm edit changes response to increments, preserving the initial angles. Grip restores tilt with flex preserved. Spin reverses the changed component in the two affected rooms. The effects interact strongly. Restoring a grip without changing a posture prepared for the other grip can hurt. This is conditional on the actual history, with no new sensor feedback.

Run `python -m scripts.continual.exchange_start` then `python -m scripts.continual.exchange_effect`. Recorded CPU 38.32 s excluding external processes.
