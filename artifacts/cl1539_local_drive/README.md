# CL1539 · Four commands from a common approach

**Keep the acquired response for a direct action test. Stop the online update.** A frozen acceleration table cut signed point speed error nearly in half compared with the per-joint command filter. A new write after each measurement made speed and angle estimates slightly worse. Faster motions often cost a legal return.

[Protocol](PROTOCOL.md) · [Model](../../scripts/continual/local_drive.py) · [Replay and scoring](../../scripts/continual/local_drive_score.py) · [Results](results.json) · [Tests](../../tests/test_local_drive.py)

## Which information was available

Acquire acceleration from 16,779 intervals of CL632 on games 12–23. Interpolate on the latest encoder speed and the remaining reference gap after one more interval at that speed. Clamp the two inputs at the table edges, avoiding a long extrapolation like [CL1531](../cl1531_signed_response_state/README.md). Each new read adjusts the local table by a quarter of its residual with normalized least mean squares. Compare with the frozen prior at the same measured state, resetting updates at each cue, moving the writes to the next axis and a CL1526 eight-interval command filter.

Test on all 56 approaches of games 0–11. [CL629](../cl629_block_credit/README.md) provided three different four-write interventions per cue starting 12, 8 and 4 reads before the rounded optical forecast. Each had an unchanged branch and opposite changes using the historic assisted inverse. All share the real command and encoder prefix through the decision. The reader checks these and the actual bounded changes, launch split and unchanged trajectories against the previous archives. All windows were available. These are historical development launches with new comparisons, no fresh roster.

Each forecast uses just the prefix available at the decision and rolls out the four applied references. The alternative branches never write back. Process the unchanged branch once in chronological order, 1,410 updates including some after the last decision. Each later probe starts from a fresh measured state. This tests the direct effects of intervention and the learner's choices on recorded prefixes. Following a selected branch would change later exposures.

## Accuracy versus action

Primary comparison at the last two reads of the final block. Mean absolute errors of the half-difference between signed branches, averaging reads within cue, cues within launch and then launches. Speed includes rotation at the same incoming forecast. Loft is the forward-facing blade elevation. The midpoint shift from unchanged is also scored.

| Model | Speed (m/s) | Loft (°) | Distance (mm) | Balanced speed sign | Balanced loft sign |
|---|---:|---:|---:|---:|---:|
| Update | .0586 | .294 | 1.74 | .849 | .979 |
| Frozen | .0563 | .276 | 1.67 | .857 | .979 |
| Reset each cue | .0580 | .279 | 1.71 | .857 | .977 |
| Exchanged updates | .1483 | 1.071 | 6.58 | .634 | .842 |
| Per-joint command filter | .1120 | .415 | 4.34 | .756 | .906 |
| Zero effect | .1444 | 1.586 | 7.42 | 0 | 0 |

The frozen table got 24/30 positive and 79/82 negative speed effects and all 11 negative loft effects. The updated model's midpoint errors were .0575 m/s and .227° vs .0526 and .239° frozen. Updating beat the command filter by 48% and 29% on the primary errors, still ahead omitting any one launch. It beat frozen on only five of twelve launches for each measure.

**Only two cues offered a protected speed gain** of .05 m/s or more with loft within .5° and change in center mismatch within 3 mm at both reads. The updating model selected one, correctly, preserving all 44 original legal returns. Frozen and reset each moved once on a different trial, violating protection and losing one return. Without the guard, updated and frozen picked faster motions that actually raised average point speed by .083 and .081 m/s while lowering loft by 1.11° and 1.15°. Each lost four legal returns, including one opening, and saved none. The command filter lost five. Only the last block is used for legal comparisons because the earlier CL629 interventions continued under a policy trained with outcomes on this same archive.

## Does fresh learning matter at high lag?

Across all 168 decisions, the 28 with positive shoulder lag of at least one stride came from seven launches. Averaging all five axes, final signed velocity error fell slightly from .0245 to .0237 strides per read with updates. The shoulder itself worsened from .0292 to .0298. On the 13 decisions above 3.46 strides both tables predicted no shoulder velocity difference. Measured error was .0227 strides per read. This subset uses the current reference, while CL1531 compared against the next applied reference.

Average final velocity error for openings was .00396 updated vs .00390 frozen, on replies .01453 vs .01472. On 30 ordinary decisions in the cue following a high-lag cue it was .00805 vs .00798. No convincing retention or benefit from updates. No claim of delivery at actual contact, active improvement or qualification.

## Reproduce

From the repository root with NumPy, four tests passed. Full analysis used 4.84 process CPU seconds on core 3. An initial reporting attempt encountered the previous study's hard-coded role name and stopped before scoring. No method or criterion changed.

```sh
export PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 3 .venv/bin/python -m scripts.continual.local_drive_score
taskset -c 3 .venv/bin/python -m pytest -q tests/test_local_drive.py
```
