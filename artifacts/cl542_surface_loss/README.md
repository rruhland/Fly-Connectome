# CL542 · Which part of table experience survived the task change?

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/surface_loss.py) · [Evaluation](../../scripts/continual/table_reflex_score.py) · [Evidence](results.json) · [Matched controls](../cl543_split_transfer/PROTOCOL.md)

**The table player's typical effort was too large. The measured racket response was useful.** The approach to blade orientation also mattered in this small sample. Use [CL541](../cl541_table_reflex/README.md) steering with a separate estimate for the object moving relative to the tool. Each first drop begins with only table experience. Two known releases on two rigs. The shifted view also changes body, delay and object properties. The controller and study design have had extensive simulation development.

| First six seconds, consecutive flights | High lower | High upper | Shifted lower | Shifted upper | Total |
|---|---:|---:|---:|---:|---:|
| Separate racket response and steering | 17 | 8 | 10 | 14 | 49 |
| Shuffled steering examples, same response | 10 | 5 | 13 | 7 | 35 |
| Passive table response, same steering | 1 | 2 | 1 | 1 | 5 |
| CL524 | 17 | 15 | 9 | 11 | 52 |
| Stationary | 3 | 3 | 3 | 3 | 12 |

Compared with shuffle, +10 high, +4 shifted, +7 overall excluding the best gain. Displacement from release to the second contact was lower on all four paired drops (21, 13, 19, 18 mm vs 26, 28, 23, 26 mm). The third drop still lost three flights. The four main runs all lasted to the time limit, which can extend past the end of the qualifying sequence. No individual joint hit the cap on the first two driven writes. The narrowest sampled blade clearance was 2.55 mm. Worst motor p99 reached 29.17 ms under competing load. No physical readiness follows.

## Which assumptions remain

Estimate the ratio e of departing to approaching relative speed along the measured normal by least squares on 256 readable CL166 contacts, including failures. Relative speed is unchanged by adding the same velocity to ball and tool. Use (1−e)/(1+e) as speed gain, .05276. This compensates the estimated loss in a simple normal collision. It remains a designed speed maintenance objective. The law is closely related to CL442's midpoint transform. This experiment does not remove that physical assumption. The lateral response comes from observed table actions and does not read any departing ball labels. No height, lateral target or outbound velocity is supplied during a drop.

The passive control uses 66 consecutive camera pairs on CL405 inbound table bounces, gain .11855. The measurements include tracking lag, gravity and irregularities around the reversal. It is a different source **and** estimator. This comparison cannot identify a material coefficient, or establish automatic discovery of what to transfer. The shuffle comparison changes just the training association. One shuffle, four development releases and imperfect surface comparators warrant independent testing against a simple analytic law.

Run `python -m scripts.continual.native_batch surface_loss 0 3`, repeat with 1 2, then `python -m scripts.continual.table_reflex_score --split --full`. Same private profile and environment as CL524. Native replay and masked command verification on all twelve drops. Primary, 233.71 worker CPU seconds and 60.96 + 131.89 seconds elapsed.
