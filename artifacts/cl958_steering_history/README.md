# CL958 · The largest loss started before the learner could update on that drop

[Protocol](PROTOCOL.md) · [Intervention and verification](../../scripts/continual/steering_history.py) · [Results](results.json)

Take the fourth release of each CL957 room. Hold the learned CL956 starting fit common. Cross the effect of the first three CL957 drops with learning during the fourth. Only the steering fit changes. The plain locked and fully updating corners reuse CL957. New runs start with either the original prior and online learning or the current carried coefficient locked for the whole drop.

| Release | Prior locked | Learn here only | Previous three only | Continue both |
|---|---:|---:|---:|---:|
| 95704 | 20 | 21 | 20 | 20 |
| 95709 | 2 | 2 | 2 | 2 |
| 95714 | 22 | 11 | 2 | 2 |
| 95719 | 3 | 3 | 3 | 3 |

For 95714 the coefficient rose from 5.53 to 8.39 before the fourth release. With or without updates during that release, the carried learner issued identical commands. Its first difference from the locked prior came at tick 23, before its first new label at tick 25. Both saw the same estimated −42.7 mm offset and +64.4 mm/s lateral velocity. Carried memory requested the 4° pitch limit, the prior 2.80°. With only current-drop updates, commands first differed at tick 41.

The largest single shift (+1.83 per second) came from tick 43 on 95711. A requested 4° yielded an estimated 0.17° at the chosen deadline. The lateral position error forecast was −96 mm. The learner tried to teach a correction of −1.04 m/s, far outside what its pitch mapping could express. [CL959](../cl959_attainable_credit/README.md) tests whether fixing this mismatch protects later play.

Selected diagnosis on reused simulated releases, eight-second cutoff, assisted preparation. It establishes sensitivity to prior experience on one case. Recorded Python CPU 67.33 s excluding Node.

```sh
python -m scripts.continual.native_batch steering_history 0 1 2 3
python -m scripts.continual.steering_history score
```
