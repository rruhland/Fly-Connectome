# CL579 · Intermediate heights erase the robust gain

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/imitation_audit.py) · [Verifier](../../scripts/continual/imitation_audit_score.py) · [Evidence](results.json) · [Tests](../../tests/test_effect_resolution.py)

Replayed 930 native branches from CL577 using the exact original movements and the imitation control. Confirmed all nominal awards and the per-movement three-height flag. The same joint commands replay on changed shots. No altered visual feedback or fresh games.

| Legal | Nominal | −1 mm | +1 mm | −.5 mm | +.5 mm | All five |
|---|---:|---:|---:|---:|---:|---:|
| Rolling | 69 | 70 | 71 | 71 | 72 | 62 |
| Imitation | 73 | 72 | 74 | 71 | 73 | 62 |

The nominal gains came from 12352 leg 3, 10556 opening, 8413 leg 1 and 7223 leg 5. Three five-height wins displaced three others including two openings. Stop this control despite the improved total. Stronger training must address how the same body reacts to small changes in arrival. CPU time is the sum from native workers.

Use CL524 settings and run `python -m scripts.continual.native_batch imitation_audit 0 1 2 3` then `python -m scripts.continual.imitation_audit_score`. Reported CPU seconds were 69.00.
