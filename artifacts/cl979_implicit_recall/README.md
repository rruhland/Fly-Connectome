# CL979 · Recognizing earlier movement from joint commands

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/implicit_recall.py) · [Per-history results](results.json)

**The learner recovered much of its earlier prediction accuracy without task labels.** On returning to bouncing, first-30 error fell 11.9% vs starting over. Three of four histories improved. The last table return exceeded the assisted error by 11.3%, missing the 10% limit. Keep the idea for tests on more useful outcomes. No evidence here of better ball play.

Each copy started with CL651 command knowledge. Four independent sequences interleaved CL968 broad bouncing, three CL930 carry games, CL977 constant bouncing and another three CL930 games. Same [CL978](../cl978_shared_undo/README.md) adapters, target and averaging. The learner receives only features derived from current and past normalized reference changes. Its two memories start with prior table experience and an empty alternative. Each interval provides one observation of which joints are moving, whether the increments are large and whether they oppose one another. Compare frequencies with add-one smoothing in each memory. Use a two-state Bayesian filter with symmetric switching probability 1/90. Forecast with the resulting weights. Store the observed symbol and correction in the alternative when it has majority weight. Keep the initial memory intact.

| Overall mean squared error | Inferred from commands | Cumulative loss | Switching on loss | Pooled | Explicit task memories | Zero |
|---|---:|---:|---:|---:|---:|---:|
| Bounce | .13588 | .13807 | .13949 | .15821 | .13638 | .17318 |
| Table | .01294 | .02508 | .01446 | .01369 | .01279 | .01283 |
| Bounce again | .11008 | .13149 | .13583 | .14180 | .11080 | .16145 |
| Table again | .01205 | .02047 | .01303 | .01347 | .01082 | .01088 |

Mean weight on earlier table knowledge was 4.5%, 98.8%, 4.2% and 98.4%. Switching on loss applies the same switch probability to the CL978 error weights. Using the previous command posterior without seeing the current pattern gave .01273 on final table return. Zero often matched or beat the best table predictor because immediate reversals were rare there.

First 30 supported intervals after returning to bounce, in history order, gave .0964 vs .1192 from scratch, .1089 vs .1486, .1276 vs .1167 and .1599 vs .1751. Average .12322 vs .13990, with .12445 for explicit memories. At initial exposure .14492 vs .14371 from scratch. No initial advantage. The last table return had 118, 589, 288 and 640 supported intervals. Shortest history was especially sensitive to errors at the switch.

These offline sequences use different controllers as well as different tasks. The predictor may recognize the command generator. It has two slots and supplied normalization. The task-specific comparison knows exactly when to switch. Neither the role of physical skill nor the benefit in real games follows from these results.

Run `python -m scripts.continual.implicit_recall` with CL972 dependencies. 3.70 Python CPU seconds.
