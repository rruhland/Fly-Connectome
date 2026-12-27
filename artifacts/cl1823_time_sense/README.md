# CL1823 · What can current tracking tell a learned timing rule?

Advance or retard the [landing motor](../cl1774_landing_play/README.md) using the change in a learned joint rate under a one-read shift in forecast lead. Query the earlier [rate law](../cl1600_monotone_drive/README.md) twice at the current observation with a common .45 response estimate. Clip the resulting direction to ±4 counts before weighting. Each pitch joint uses the same weights within the opening, weak or lively context. Inputs include bias, learned early arm response, issued travel and rate, deviation from mean pitch travel, discrepancy between current command and encoder, measured increment and prediction error. No future sample enters the decision.

[Fit](../../scripts/continual/time_sense_fit.py) with 24 generations of 16 paired perturbations per law. Reissued 80 practice records, 76 active. Both full feedback and separately trained command-only timing changed the training score from 123 to 127 nominal powers. The objective also accounts for timing shifts and movement. Erased removes the extra body terms from full at evaluation. Restricted omits them throughout fitting and evaluation. Frozen uses full weights and freezes the arm observer after Ready. The underlying landing controller still learns its own body response with erased and restricted.

[Screen](../../scripts/continual/time_sense_score.py) using 64 earlier CL1770 and CL1787 camera histories and 32 CL1822 histories on two arms for the same 16 paired releases. Each row uses its own resulting joint feedback, while optics and independent stopping stay on the earlier history. Floors are sums of per-offer minima across 13 timing shifts. Turns use the archived pitch-motion window.

| Timing rule | Broader powers / floor | Rapid measured / issued | CL1822 powers / floor | Rapid measured / issued |
|---|---|---|---|---|
| None | 88 / 83 | 46 / 33 | 40 / 40 | 19 / 16 |
| Full | 90 / 82 | 35 / 31 | 39 / 37 | 10 / 6 |
| Erased | 90 / 85 | 44 / 35 | 40 / 39 | 14 / 7 |
| Restricted | 88 / 81 | 39 / 29 | 40 / 39 | 14 / 7 |
| Frozen | 91 / 82 | 39 / 36 | 40 / 38 | 11 / 6 |

Full gained five powers and lost three on the broader films, then lost one on the delayed arm. Frozen displaced a broader opening. Erased and restricted both met the screening conditions. [Responsive play](../cl1824_time_play/README.md) included full for diagnosis. No online transfer conclusion from these films. CPU 174.87 s including fitting.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/time_sense.py) · [Tests](../../tests/test_time_sense.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
.venv/bin/python -m scripts.continual.time_sense_fit
.venv/bin/python -m scripts.continual.time_sense_score
.venv/bin/python -m pytest -q tests/test_time_sense.py
```
