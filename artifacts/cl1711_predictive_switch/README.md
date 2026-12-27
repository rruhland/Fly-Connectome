# CL1711 · Three memories recovered earlier motion without task labels

**Retrieving old estimates reduced interference. Sharing across tasks gave no further advantage.** On 228 recorded table movements, prediction error fell from .902 to .635 encoder counts. On 24 bounce movements it fell from 1.254 to .374. Giving each task an independent copy of the same learner reached .633 and .366 respectively. The first read after a change was especially costly.

[Protocol](PROTOCOL.md) · [Observer](../../scripts/continual/predictive_switch.py) · [Replay](../../scripts/continual/predictive_switch_trials.py) · [Scoring](../../scripts/continual/predictive_switch_score.py) · [Histories](trials.json.gz) · [Results](results.json) · [Tests](../../tests/test_predictive_switch.py) · [Hashes](files.sha256)

[CL1707](../cl1707_interleaved_pitch/README.md) interleaved six archived bounce episodes with 12 native table launches four times. Adding data from either task worsened prediction on nearly every upcoming movement of the other task. Here every observer gets the exact combined player's commanded pitch increments and rounded encoder receipts in the same order. Both tasks supply 30 Hz intervals. The body, movement scale and within-interval command timing differ. Predict the next change on all three pitch axes after receiving the command, before seeing the response. This is a comparison of learned prediction on existing movements. No changed actions, new awards or continuous games.

## How it remembers

At a movement boundary clone each retained response estimate and add a fresh CL952 prior. The previous winner starts with 90% weight. Divide the rest evenly among alternatives. The first movement starts with the prior alone. Each estimate has eight impulse coefficients per pitch joint and a shared covariance. Clear transient command history at each boundary.

Predict the weighted average of the candidate increments. When the encoder arrives, score the predictions using a three-dimensional Student t density with four degrees of freedom. Its scale matrix combines a one-count noise floor and projected parameter uncertainty. Update each temporary estimate by ordinary recursive least squares. Use the new weights on the **next** prediction. At movement end keep only the winning candidate's updates. The others retain their earlier estimates. Capacity is eight, with least recently selected replacement. This stream used three.

![Three memories and the first responses used to retrieve them](retrieval.svg)

[Figure source](../../scripts/continual/predictive_switch_plot.py). The observer saw movement boundaries, commanded increments and encoder responses. No task, setup, episode duration or outcome identified the context. All 228 table movements ended with the same memory. Bounce groups one and three selected another, groups two and four a third. The weights do not establish the true cause of each grouping.

## Protection and retrieval

Mean absolute error in encoder counts, averaged first across axes and reads per movement, then across movements. The table and bounce totals have 4,435 and 1,301 intervals respectively. The pooled observer reproduced all CL1707 response readouts. CL1707's separate diagnostic froze estimates for each movement and used common unmodified table commands. Here every adapting observer can learn within the movement on the combined actor's commands.

| Observer | Table | Bounce |
|---|---:|---:|
| Fixed population | 3.589 | .801 |
| Fresh each movement | 3.294 | .474 |
| Pooled | .902 | 1.254 |
| Previous winner plus fresh | .762 | .362 |
| Multiple memories, Gaussian score | .663 | .376 |
| Multiple memories, Student t score | .635 | .374 |
| Supplied task, one model each | .603 | .556 |
| Supplied task and bounce installation | .603 | .352 |
| Supplied task, independent routers | .633 | .366 |

Relative to pooling, the unlabeled Student t learner improved 220 table movements and worsened eight. It improved 19 bounce movements, worsened four and tied one. Omitting any one paired block from scoring left at least .204 counts of mean table improvement and .704 for bounce. The history itself remained intact in these omissions. On movements after each block's first, table error fell from .882 to .618 and bounce error from 1.256 to .344.

Seven task changes include the first visit to the table and six subsequent returns. The following table includes only the first movement after each change. Each cell averages equally across the seven movements.

| Observer | First read | Reads 2–5 | Later reads | Whole movement |
|---|---:|---:|---:|---:|
| Pooled | 2.716 | 3.783 | 1.498 | 1.782 |
| Supplied task | .756 | 2.272 | .878 | 1.123 |
| Unlabeled | 3.627 | 2.021 | .790 | 1.106 |
| Unlabeled, dormant memories hidden | 3.662 | 4.775 | 1.400 | 2.065 |
| Supplied task, independent routers | .845 | 2.165 | .790 | 1.039 |

On all three returns to the table, hiding dormant memories from the identical incoming learner made the first movement worse. The mean rose from .596 to 2.817. The unmasked learner still averaged 2.590 counts on the first read of those returns, vs .326 pooled. The first observation brought the returning table memory to at least 96% weight in each case. Earlier mistakes remain charged. On the three returns to bouncing, the installation changed and masking worsened two movements and helped one, raising the mean from .475 to .491. These temporary comparisons never changed a later memory.

The protocol's protection and table retrieval checks passed. Cross-task benefit failed. Separate routers improved **all six** returning movements over the common router. The shared learner incurs a switching cost even when it eventually retrieves the correct prior history.

## Can the first command give an earlier cue?

[Follow-up plan](ONSET.md) · [Code](../../scripts/continual/predictive_switch_onset.py) · [Data](onset.json.gz)

After inspecting the primary result, learn a preference from the size of the first issued pitch command. Store its largest absolute increment and the observer that eventually won. For each new movement favor the retained winner paired with the nearest earlier size. Break ties by recency. Compare with rotating prior associations halfway through the history and with rounding the size key to whole counts. Repeat after spacing the six bounce movements evenly within each table block, preserving within-task order. The columns headed switch report the first read at a task change. Other columns cover all movements.

| Preference | Switch, 7 changes | Table | Bounce | Switch, 47 changes | Table | Bounce |
|---|---:|---:|---:|---:|---:|---:|
| Previous winner | 3.627 | .63503 | .374 | 3.899 | .64761 | .447 |
| Nearest size | .920 | .63536 | .368 | .582 | .63582 | .368 |
| Rotated association | 2.739 | .65718 | .431 | 2.478 | .65453 | .438 |
| Rounded size | 2.739 | .63601 | .374 | 1.861 | .64095 | .417 |

**Do not adopt this cue.** Every bounce started at exactly seven counts. None of the 228 table approaches did. Rounding the lookup key removed much of the apparent gain. The small increase in overall table error on the original order also failed the no-loss condition. These command sizes could identify the recording source. The command is already issued, so this comparison offers no way to improve the first action itself.

## Reproduction

One CPU. Trial generation took 5.2 CPU seconds, scoring .4 seconds and the follow-up 6.3 seconds. Producers create new files exclusively. Use a clean output directory retaining both plans for generation. The tests and hash checks work directly with this archive.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
taskset -c 3 .venv/bin/python -m scripts.continual.predictive_switch_trials
taskset -c 3 .venv/bin/python -m scripts.continual.predictive_switch_score
taskset -c 3 .venv/bin/python -m scripts.continual.predictive_switch_plot
taskset -c 3 .venv/bin/python -m scripts.continual.predictive_switch_onset
taskset -c 3 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_predictive_switch.py
sha256sum -c artifacts/cl1711_predictive_switch/files.sha256
```
