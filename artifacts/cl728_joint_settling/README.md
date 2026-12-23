# CL728 · A single damped shoulder mode missed the recorded reversals

[Protocol](PROTOCOL.md) · [Simulator fit](../../scripts/continual/joint_settling.cjs) · [Results](fit.json)

**Reject both the nominal and stress candidate.** The model reproduced neither of the two recorded above-threshold shoulder reversals in the all-target hold on Desk 65 activation 56. Stop before the rendered comparison. [CL729](../cl729_recorded_motion/README.md) tests sensitivity to a measured disturbance separately.

| After last write selection on 56 | Recorded | CL696 | Fitted |
|---|---:|---:|---:|
| Total shoulder travel, ° | 1.130 | .543 | .668 |
| Travel after 100 ms, ° | .790 | .187 | .166 |
| Mean absolute error of increments, ° | — | .124 | .113 |
| Reversals above 3°/s | 2 | 0 | 0 |

Times +633.04, +766.15 and +866.24 ms bracket the observed reversal pattern. Approximate one cycle between the positive peaks, use their amplitude ratio about zero to estimate decay, and fit the two bounded terms on changes from the final shoulder command at +566 ms onward. These assumptions give 26.94 rad/s and decay 4.55/s. The fit assigned zero weight to replacing the old step and 0.26 to adding a decaying sine. The simulator uses a fixed 30 Hz clock for command response. Reported late travel and reversal rates use logged timestamps. The scored all-target hold starts later at +599.46 ms.

On the seven other known R8 activations, whole-history increment error rose from .104° to .125° and position error from .373° to .387°. Only one trajectory improved for each metric. A fitted period on one activation cannot identify a physical mechanism. There is no evidence for a new actuator setting or for a new live correction.

```sh
node scripts/continual/joint_settling.cjs | diff - artifacts/cl728_joint_settling/fit.json
```
