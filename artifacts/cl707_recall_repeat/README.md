# CL707 · Recognition replicated. The benefit of carrying timing did not.

[Registered test](PROTOCOL.md) · [Implementation](../../scripts/continual/recall_repeat.cjs) · [Full results](results.json) · [Development comparison](../cl706_timing_recall/README.md)

**Stop tuning this timing archive.** The learner ranked the original body memory first on all 16 returns after six encoder intervals. Across the 32 repeat visits it achieved 15 four-hit openings vs 14 with fresh timing. Three wins and two displaced successes left no advantage after removing the strongest history. On return to A it actually trailed 6 to 8. Providing the correct identity to a separate diagnostic gave only two additional four-hit openings over fresh learning across the repeats.

## Independent panel

Sixteen A B B A histories, 64 new offers per method. Same four synthetic bodies as CL706 with new initial ball conditions. The first two stages are novel to the learner. Each stage contains four releases per horizontal velocity quadrant. Only timing memory can persist. All unassisted methods see the same types of projected observations, encoder feedback and public goal. Each follows its own actions. All methods issued a movement on all offers.

| Timing method | First A | First B | Second B | Return A | Repeat fours /32 | All pairs /64 | All triples /64 | All fours /64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fresh each time | 7 | 7 | 6 | 8 | 14 | 59 | 48 | 28 |
| Pooled | 7 | 4 | 5 | 5 | 10 | 46 | 32 | 21 |
| Prediction-weighted | 7 | 6 | 9 | 6 | 15 | 57 | 43 | 28 |
| Equal weights | 7 | 5 | 7 | 4 | 11 | 50 | 38 | 23 |
| Exchanged axes | 7 | 5 | 8 | 5 | 13 | 56 | 45 | 25 |
| Fixed lead | 5 | 5 | 7 | 6 | 13 | 52 | 39 | 23 |
| Fresh, hold reference | 5 | 4 | 5 | 3 | 8 | 49 | 35 | 17 |
| Assisted identity | 7 | 7 | 7 | 9 | 16 | 60 | 52 | 30 |

A four-hit opening requires four consecutive contacts, each over 10 mm/s upward normal face speed and at least 45 mm actual rise. The first four stage columns count these openings. The assisted arm had direct access to the evaluator's body index for memory lookup. It updated the returned fit normally. It is neither a deployable method nor a guaranteed upper bound.

## What changed the decision?

* On repeats the archive beat pooling by five, equal weighting by four and exchanged axes by two. The registered comparison required four more than fresh learning as well. It also lost two pairs to fresh on the first B. First six-interval mean error on repeats was 0.070° vs fresh 0.099°. The assisted prior reduced it to 0.043°. Better actuator prediction did not yield consistent improvements in sustained contact.
* Pooling had a particularly large switching cost. On first B, pairs fell to 8/16 from 15/16 fresh. Keep new observations separate from earlier histories when testing generalization. Do not carry a large pooled fit into an unknown body by default.
* Within-drop timing vs the fixed two-read lead passed this panel's margin with 59 vs 52 pairs, 48 vs 39 triples and 28 vs 23 four-hit openings. The five net additional four-hit openings came entirely from the rate-limited family. This is mixed across studies. CL706 missed the margin.
* Proportional recovery beat holding the last reference 28 to 17 on four-hit openings. It gained 12 on the curve family and lost one on the rate-limited family, failing the cross-family requirement. Among off-face endings it finished near rest 46/50 vs 0/62. Keep both as controls. No readiness claim from a terminal observation.

## Implications

A repeated arm was easy to identify on these discrete simulated families. The opportunity for recall to help was small given a working table prior and a short within-drop learning delay. A selected old regression can also become confident too late to affect the opening. Future comparisons should measure **when** the evidence changes a useful action, under changes to cameras, sensing delay and grip in addition to body response. Avoid tuning retrieval against these releases. Test continual acquisition in variables where fresh learning still costs useful strikes, then play active table games to measure retention.

```sh
node scripts/continual/recall_repeat.cjs | diff - artifacts/cl707_recall_repeat/results.json
```

The full analysis ran in V8 with public GitHub inputs and reconstructed the CL694 table donor. It checks disjoint seeds, common cold starts for memory arms and fresh starts for both novel bodies of the assisted control. Historical modules only gained exports for reuse. The projected finger, registered cameras and known ready pose remain assistance. No native simulation, Node wrapper, operator trials or physical access.
