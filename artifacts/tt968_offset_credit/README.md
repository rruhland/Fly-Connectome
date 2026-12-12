# Credit at predicted low and high contact offsets

[Design](protocol.json) · [Training results](summary.json) · [Code](../../scripts/experimental/tt968_offset_credit.py)

After examining TT966 predictions, fit two cutoffs on the estimated vertical distance of ball relative to paddle. Use TT966 awards from trying each action during practice. A saved return earns one and losing a win costs two. A change needs at least two net points in the corresponding tail. The full training set chose slower closing below −41.47 mm and less pitch above +14.38 mm.

| Evaluation on the 109 training cases | Interventions | Net saves | Lost wins |
|---|---:|---:|---:|
| Full fit | 36 | 8 | 0 |
| Fit on earlier launches only | 17 | 4 | 0 |
| Leave entire launch out | 35 | 6 | 0 |

The choice of variable used the results of the whole cohort. None of these scores is independent evidence of transfer. Test under a reactive partner with new launches. Run `python -m scripts.experimental.tt968_offset_credit run`.
