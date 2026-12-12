# Pooled low correction

[Plan](protocol.json) · [Training](fit.json.gz) · [Outcomes](summary.json) · [Implementation](../../scripts/experimental/tt959_low_feedback.py)

At the last ordinary visual update, take the TT830 projected height at y = −1.53 m. Train on all 22 TT957 approaches below 1.02 m. Three rounds of paired changes optimize a single eight-control adjustment to five joints. The training rule receives binary legal awards. The simulator privately restores the native scene. Reference labels matched all 45 real results.

| Practice data | Original | With adjustment | Reversed |
|---|---:|---:|---:|
| TT957 fit | 9/22 | 14 | 8 |
| TT919 combined | 8/13 | 7 | 5 |
| TT934 early | 5/10 | 5 | 5 |

The five gains came on projected lateral positions from −24 to −16 cm. On the other launches, none of the ten faults recovered. Stop this movement. These were historical feedback rehearsals. Later arrivals and opponent replies were not scored.

Run the module with `run` to rebuild from the pinned inputs. See [tests](../../tests/test_tt957_mixed_practice.py).
