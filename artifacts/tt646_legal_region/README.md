# Do two independently controlled phases provide enough authority?

**Stop at the action test.** A legal alternative existed for 11 of the 23 nominal practice failures, one short of the 12 required. No constraint readout was fitted. At least one change also lost 28 of the 125 nominal successes.

An independent Sol review proposed constraining early and late drive separately against the legal region. The experiment varied each of five joint rates by ±0.24 across the first two or the second two controls of TT645's movement, keeping the remaining predicted rates. All 3,108 comparisons use the isolated nominal model. The approximate projected net and landing boundaries identified 104 of 125 nominal legal movements and 20 of 23 faults. Balanced accuracy was 85.08%, narrowly above its separate gate. The scoring took 51.2 CPU seconds.

| Original outcome | Count | Original median center separation | Median best separation over all choices | Original >70 mm |
|---|---:|---:|---:|---:|
| Legal | 125 | 38.8 mm | 32.6 mm | 5 |
| Fault with a legal alternative | 11 | 78.6 mm | 62.9 mm | 6 |
| Fault with no legal alternative | 12 | 91.1 mm | 83.6 mm | 9 |

These are modeled minimum ball-to-paddle-center distances through approach, available to the training evaluator alone. The association motivates testing a change to the whole predicted movement.

[Protocol](protocol.json) · [Results](summary.json) · [Training comparisons](../../scripts/experimental/tt646_legal_region.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt646_legal_region "$i" & done
wait
python -m scripts.experimental.tt646_report
```
