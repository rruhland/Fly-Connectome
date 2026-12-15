# CL296 · The changed arm can predict the table, sometimes misleadingly

[Protocol](PROTOCOL.md) · [Memory](../../scripts/continual/associated_changes.py) · [Replay](../../scripts/continual/associated_score.py) · [Histories](results.json)

The arm starts with its last optical table estimate. After six commands it reads its joint encoders and compares changes to the earlier CL235 movement models under two possible delivery times. It updates the program using both the learned table transition rate and its learned association between the observed drive and the later optical response. Each model receives weight proportional to its track record predicting the later class. Test feedback uses optical residuals obtained before contact, including on strokes that subsequently failed. The outcome restrictions remove all updates of the designated type. The reward itself is not the training label.

Each column contains the same 40 CL295 first replies in four schedules. Relative signs and starting signs are balanced. Aligned and opposite mappings both count as stable associations. Independent uses a separately drawn sequence of switches. Reversal changes the relationship halfway through. Each run starts separately.

| Controller | Stable relationship | Independent | Reversal |
|---|---:|---:|---:|
| Online mixture | 66 | 52 | 57 |
| Only update after wins | 56 | 54 | 55 |
| Only update after faults | 65 | 57 | 61 |
| Temporal only | 54 | 54 | 54 |
| Association only | 67 | 58 | 58 |
| Previous optical class | 58 | 58 | 58 |
| Drive action alone | 56 | 56 | 56 |
| Mixture without drive action | 55 | 41 | 44 |
| Permanently link changes | 59 | 59 | 59 |
| Simple joint predictor | 49 | 45 | 43 |
| Original | 48 | 48 | 48 |
| Supplied settings | 79 | 79 | 79 |

With stable associations, online vs previous class made 30 vs 23, 17 vs 15, 19 vs 20. It saved 13 and displaced five, +6 without the best launch. Stable returns improved 40 → 49. On 84 changes the counts were 23 → 31 and on 72 revisits 19 → 27. The joint inference with previous movement practice was correct on 160/160 under this schedule vs 117/160 with the simple predictor. The optical label matched 148/160. When changes were independent, the mixture inferred only 74/160 table settings correctly. It made six fewer returns than retaining the previous optical class.

Fail the advancement check. The one-point pooled effect of removing successful shots is fragile and inverts in the stress tests. The inference task uses two designed motor responses. All chosen prefixes are reconstructed from public references within 1e−10, allowing floating-point variation against the cut reference. Data are paired conditional decisions with archived vision from CL295. Run associated_score in scripts.continual under CL161 settings. Replay used .68 CPU seconds.
