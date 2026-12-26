# CL1362 · Fewer reversals with a cost in play

[Protocol](PROTOCOL.md) · [Increment projection](../../scripts/continual/span_motor.cjs) · [Sessions](../../scripts/continual/span_motor.py) · [Verification](../../scripts/continual/span_motor_score.py) · [Results](results.json)

On the four short-drop rooms the [retrained motor](../cl1361_supported_motor/README.md) reduced extrapolation and rapid direction changes, losing one single and one pair in net power relative to the parent. The [observed range](../cl1360_command_overlap/README.md) is a reference for experiments, with no hardware safety meaning. Training and all comparison panels are development data.

| 32 drops each | Hits / pairs | Weaker hits | Missed activations | Outside range during learned readout | Outside during fallback |
|---|---:|---:|---:|---:|---:|
| Parent CL1358 base | 19 / 1 | 4 | 1 | 128 / 557 | 9 / 133 |
| Earlier CL1339 | 19 / 1 | 2 | 0 | 157 / 583 | 8 / 128 |
| Practice and project | 17 / 0 | 2 | 0 | 0 / 582 | 13 / 122 |
| Projection removed | 18 / 1 | 3 | 1 | 128 / 557 | 10 / 126 |

The projected motor gained powered seconds on 133013, 133014 and 133021 against the parent. It displaced 133004, 133005, 133017, 133025 and the pair on 133031. Two hits on four first offers and two on four second offers in every comparison. No held activations, sustained warnings or triples. The fallback outside the learned interval still exceeded the recorded range in 11 of 32 drops. These measurements end at stop and exclude later preparation.

### Matched simulated motion

- Over 22.20 matched seconds against the parent, projection after practice reduced rapid reversals from 1.216 to .631/s and median jerk per speed from 551 to 529/s². Median speed decreased from 18.05 to 17.21.
- The same practice without projection also reduced rapid reversals from 1.252 to .715/s and median jerk per speed from 551 to 489/s² at higher median speed, 18.05 to 18.68. This comparison uses 22.37 matched seconds.
- Comparing both new arms directly, projection reduced rapid reversals from .890 to .668/s but increased jerk per speed from 498 to 529/s². These results do not demonstrate smoother hardware.

Keep both motors as comparisons. Neither improved overall play. See [complete sequence overlap](../cl1363_sequence_overlap/README.md). Rebuild with `python -m scripts.continual.span_motor policy`, `python -m scripts.continual.native_batch span_motor 0 1 2 3`, repeat the batch with 4–7, then `python -m scripts.continual.span_motor_score`. CPU 340.09 s generation plus 119.80 s replay excluding external processes.
