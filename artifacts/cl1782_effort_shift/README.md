# CL1782 · Saving effort can still cost more turns

**Stop direct perturbation training for this correction.** On the 20 weak releases the specialist gained two powered pairs and displaced no openings. It also increased rapid measured pitch turns from five to 17 on those same releases. On 20 livelier ones it lost five powers and displaced two openings.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/effort_shift.py) · [Results](results.json.gz) · [Tests](../../tests/test_effort_shift.py) · [Hashes](files.sha256) · [Scorer](../../scripts/continual/effort_shift_score.py) · [Broad](both.json) · [Weak](weak.json)

Use the [CL1781](../cl1781_rise_reserve/README.md) grade. Fit a shorter five-window function of the first forecast with a separate contribution from the current revised rebound ratio. Permit changes only when mean predicted completion after three reads exceeds .514. Explicitly charge for measured and issued rapid turns. Practice used eligible CL1726, CL1737 and CL1749 films. Screen once on the CL1750 and CL1774 subset, all previously examined. These actions still inherit the original camera sequence. Removing the gate applies the fit to every speed. Erasure suppresses the added optical term and preserves ordinary feedback.

| Motor | Weak / lively powers | Total / timing floor | 45 / 50 mm rises | Powered pairs | Blanked openings | Measured / issued rapid |
|---|---|---|---|---:|---:|---|
| Ordinary | 20 / 29 | 49 / 46 | 61 / 58 | 14 | 0 | 23 / 20 |
| Both | 19 / 31 | 50 / 48 | 60 / 57 | 14 | 0 | 30 / 26 |
| Weak | 22 / 24 | 46 / 40 | 62 / 57 | 15 | 2 | 39 / 38 |
| Both without gate | 19 / 30 | 49 / 49 | 60 / 57 | 14 | 0 | 30 / 30 |
| Weak without gate | 22 / 23 | 45 / 41 | 62 / 57 | 15 | 2 | 37 / 45 |
| Both erased | 20 / 28 | 48 / 45 | 61 / 57 | 14 | 1 | 23 / 23 |
| Weak erased | 22 / 23 | 45 / 40 | 62 / 58 | 14 | 3 | 37 / 33 |
| Ordinary frozen | 20 / 28 | 48 / 45 | 58 / 54 | 13 | 0 | 25 / 23 |
| Both frozen | 19 / 32 | 51 / 46 | 57 / 55 | 14 | 0 | 29 / 28 |
| Weak frozen | 21 / 21 | 42 / 39 | 59 / 56 | 12 | 3 | 38 / 32 |

Mean travel after expiry changed from .790° to .782° for the broad fit and .819° for the weak one. Peak 3.89° on all three. The broad fit gained one power overall but lost a physical rise. Next test whether the quieter demonstrations from CL1780 transfer. Used 73.83 CPU seconds.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
.venv/bin/python -m scripts.continual.effort_shift both
.venv/bin/python -m scripts.continual.effort_shift weak
.venv/bin/python -m scripts.continual.effort_shift_score
.venv/bin/python -m pytest -q tests/test_effort_shift.py
```
