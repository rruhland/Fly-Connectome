# CL042 · Shoulder tracking transferred, then stopped improving

[Plan](PROTOCOL.md) · [Analysis and tests](../../scripts/continual/shoulder_limit.mjs) · [Scores and changed predictions](results.json)

**Earlier experience reduced prediction error. Continuing to update made no difference to the chosen limits.** In this historical stand simulation, each arrival supplies a target posture and time from a teacher. Predict shoulder position at the last specified full control before that target, using only initial joint angle, requested shoulder rotation, proposed movement rate and time. Limit travel in each direction to a learned maximum distance per tick. Fit the cap on the first recorded action per arrival. Test predictions on the other actions before revealing the first action's reading. The movement proposals depend on a teacher. This is a tracking test, with no deployment or legal return credit.

The prior used 83 approaches on 42 TT2052 launches. The rapid archive provided 25 eligible approaches on 21 different launches. Approaches 40 and 54 lacked candidates. All 335 unplayed rapid alternatives had measurements. We average absolute error within each approach and then over approaches. The first five include repeated launches. The large-lag columns count individual movements whose requested shoulder angle exceeded measured angle by at least 100 mrad.

| Model | First five, mrad | All, mrad | Detected of 106 | False alarms of 229 | Played first action, mrad |
|---|---:|---:|---:|---:|---:|
| Carry | 43.6 | 63.7 | 94 | 25 | 88.4 |
| Frozen | 43.6 | 63.7 | 94 | 25 | 88.4 |
| Reset | 62.6 | 79.4 | 78 | 13 | 93.1 |
| Wins only | 43.6 | 63.7 | 94 | 25 | 88.4 |
| Faults only | 43.6 | 57.8 | 94 | 21 | 88.4 |
| Shared across directions | 43.1 | 58.4 | 94 | 21 | 87.8 |
| Fixed 0.04 rad per tick | 110.7 | 130.1 | 26 | 0 | 169.7 |
| Perfect tracking assumption | 114.3 | 164.1 | 0 | 0 | 169.7 |
| Best constant in hindsight, 0.01 | 43.1 | 64.2 | 94 | 25 | 87.8 |

Compared with reset, carry improved 79 and worsened 46 unplayed predictions. Removing its most favorable launch, 2784, left a 7.78 mrad mean advantage. Earlier probes on 1,122 unplayed TT2052 movements stayed at 72.73 mrad before and after rapid exposure. Identical decisions on rapid for carry, frozen and wins only explain why the continual improvement criterion failed. Practice on both archives has been studied before. Do not read the 335 movements as independent replications.

**Exploratory influence check.** The faults-only and common models improved late in the run. Removing launch 11911 from scoring only, without retraining, yields 57.6 mrad for carry, 57.4 for faults only and 58.0 for common. On that launch alone the errors were 209.5 versus 66.7 and 66.7. The evidence for preferring faults only is weak. Stop this cap model. Carry was within 0.6 mrad of a single best constant chosen in hindsight.

## Reproduction

The analysis used the three committed inputs at dd02c862. The JavaScript scoring and invariance checks ran directly in V8 on copies retrieved through GitHub, with ZIP CRC validation. The Node loader below is provided for reproduction from the repository with NumPy and requires no npm packages. The local Node and NumPy reproduction matched the original JSON byte for byte. It verifies Git blob hashes before decoding and writes a compact JSON report to standard output. Each changed prediction is identified by archive index and zero-based action number. The tests perturb unplayed feedback and later observations to detect leakage. Hindsight alone uses alternative outcomes for evaluation-time selection.

```sh
node scripts/continual/shoulder_limit.mjs .venv/bin/python > /tmp/cl042.json
cmp /tmp/cl042.json artifacts/cl042_shoulder_limit/results.json
```
