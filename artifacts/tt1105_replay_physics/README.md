# Two corrections to the training referee

The revised evaluator reproduced **362 of 362 historical awards** and the outgoing velocities on **338 of 338 measured racket separations**. It uses the recorded movement for each response. Results cover 264 distinct launch and leg pairs. The same approach sometimes contributes both an onset cut and one six controls later.

| Evaluator | Award disagreements | Complete angle traces with error over 1e−7 rad | Incomplete angle traces | Missing or inaccurate exits |
|---|---:|---:|---:|---:|
| TT951 | 5 | 142 | 26 | 145 |
| Correct joint rate at the limit | 5 | 0 | 26 | 11 |
| Also resume ongoing table contact | 0 | 0 | 15 | 0 |

Compare the first five joint angles at each control before the recorded first contact, through at most 32 commands. All 15 remaining incomplete traces were faults without racket separation. The largest complete angle error was 4.1e−14 rad. For every native racket separation compare the three-component velocity at release, counting missing values or norm error over 1e−7 m/s. The largest residual was 4.9e−11 m/s.

## Why the errors occurred

[TT1049](../tt1049_live_preparation/README.md) identified a legal prediction on a recorded movement that missed the table. The second joint ran into its lower limit. TT951 shortened the intended rate for the whole interval to arrive at the limit on the last of eight substeps. Native physics clips the reference at every substep and reaches the limit earlier. The [private compiler](../../scripts/experimental/tt1049_joint_limits.py) restores this behavior.

The remaining original award errors all started during a bounce. Starting the evaluator with no ongoing contact could count a single bounce twice. At every cut, inspect only events up through the last completed prefix step. Set the contact flag if a near table bounce began and the ball has yet to separate. Thirteen of the cuts had such a flag. In eleven the earlier evaluator missed a native racket separation. Five of those were legal returns.

| Historical inputs | Cuts | Earlier award errors | Revised |
|---|---:|---:|---:|
| TT957 at onset | 45 | 0 | 0 |
| TT957 at +6 | 45 | 0 | 0 |
| TT969 at onset | 142 | 3 | 0 |
| TT969 at +6 | 53 | 1 | 0 |
| TT994 at +6 | 77 | 1 | 0 |

The TT969 onset cases motivated this fix. The historical scores were known. This checks physics and award fidelity on unchanged movements. An intervention also requires updating the actions that depend on changed encoder and camera histories. No controller received an evaluator input.

## Using the evaluator

After restoring the historical cut and constructing the drive, wrap the existing TT951 or TT1035 training call. The contact flag is private to the training referee. The context restores the previous compiler when it exits.

```python
from scripts.experimental import tt1105_replay_physics as replay
from scripts.experimental import tt951_full_window_coach as coach

contact = replay.table_contact(point['events'], window['t'] + offset)
with replay.referee(contact):
    legal, cost, rates = coach.teacher(env, drives, args)
```

Run `python -m scripts.experimental.tt1105_replay_physics run`. The first compiler invocation stopped before scoring because a source marker omitted one field in the declaration. The saved [original plan](initial-protocol.json) and [corrected plan](protocol.json) preserve the same comparisons. No earlier files changed.

[Measurements](rows.json.gz) · [Summary](summary.json) · [Source](../../scripts/experimental/tt1105_replay_physics.py) · [Tests](../../tests/test_tt1105_replay_physics.py)
