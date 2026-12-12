# Learn which demonstrations to trust

**Practice reached 338/349 on repeat. First attempts stayed at 330.** The protected learner edited 13 out of 960 demonstration weights. All 13 repairs still worked at the end. Several other wins broke, so this is a limited retention result. [TT746](../tt746_credit_transfer/README.md) tests transfer.

| TT708 historical course in the nominal model | Legal | Gained vs TT742 | Lost | Opening wins |
|---|---:|---:|---:|---:|
| Unweighted TT742 | 330 | 0 | 0 | 22 |
| First attempts during learning | 330 | 1 | 1 | 22 |
| Repeat with protected edits | 338 | 12 | 4 | 23 |
| Repeat with lowest-cost edits | 330 | 9 | 9 | 23 |

At each sighting the controller retrieves earlier demonstrations and fits a local affine model. A single learned multiplier per demonstration changes its influence at all eleven readings. Current and previous joint angles and reference lag determine the feedback applied to the predicted drives. The same movement prediction and feedback run for every shot. No alternative is evaluated before acting.

Each paid movement accumulates a measure of how much it relies on each example. For each issued drive row multiply the example's local regression weight in the intercept estimate by its residual in that row. Sum the squares across commands and sightings. This estimates sensitivity and ignores some effects of weight normalization and joint limits.

After a miss, select the 12 most influential untouched examples on this shot. Rehearse 24 independent full attempts in the nominal training court, zeroing one weight or setting it to 12. Among legal options keep the edit with least estimated disruption to the current movement and all earlier earned movements. Multiply the summed sensitivity by the squared weight change. Accumulate the repaired movement's sensitivity too. Nine edits silenced examples, four amplified them. The comparison ledger takes the lowest-cost legal edit on each of the *same* lessons. It made 13 amplifications. It has no independent training trajectory.

Acquisition took 54.5 worker CPU seconds including 456 training alternatives. Endpoint comparisons took 56.9 more, setup and bookkeeping 5.3. The actual online game requirement remains open. This practice procedure uses retries in a training model.

[Protocol](protocol.json) · [Scores and edits](summary.json) · [Implementation](../../scripts/experimental/tt745_example_credit.py)

```bash
python -m scripts.experimental.tt745_example_credit run
```
