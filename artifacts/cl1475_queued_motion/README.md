# CL1475 · Restored references still lost nine legal returns

[Protocol](PROTOCOL.md) · [Feedback](../../scripts/continual/queued_motion.py) · [Trials](../../scripts/continual/queued_motion_trials.py) · [Reference audit](../../scripts/continual/queued_motion_audit.py) · [Results](results.json) · [Tests](../../tests/test_queued_motion.py)

**Reject the learned correction.** With two extra command intervals, feedback and direct catch-up returned exactly the same 71 of 93 shots. Both recovered five FIFO failures and displaced five FIFO wins. Feedback raised measured jerk per speed by 28% over catch-up. Shortening the decoder clock helped on the three-interval opening test, where it recovered five legal returns with no losses and much less added jerk.

## Matched native interventions

Reuse the [CL510](../cl510_rolling_cuts/README.md) historical cues from 24 development games. Each branch starts at the same public forecast, posture and applied reference. The [CL908](../cl908_intercept_memory/README.md) integrated player decodes a proposed five-joint movement once, without later optical revisions. A transport queue initially containing two holds delays each write by 33.33 ms at 60 Hz. Each feedback arm observes its own joint response and the newly applied reference. The queue length is known. Camera availability stays unchanged. Independent native reissue checked legality, approach, exit and landing. Undelayed proposals and all nominal contact and legal grades matched CL908.

| Two intervals | Contacts | Legal | Opening /24 | First six games /27 | Saved / lost vs FIFO | Issued turns | Measured turns | Measured jerk/speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Undelayed | 89 | 80 | 23 | 24 | 9 / 0 | .99 | 4.15 | 690 |
| FIFO | 86 | 71 | 23 | 22 | — | .99 | 4.11 | 733 |
| Shorten clock | 86 | 70 | 23 | 20 | 4 / 5 | .99 | 4.49 | 748 |
| Catch up references | 86 | 71 | 23 | 21 | 5 / 5 | .99 | 4.60 | 962 |
| Online feedback | 86 | 71 | 23 | 21 | 5 / 5 | 2.74 | 6.74 | 1,229 |
| Frozen response | 86 | 71 | 23 | 21 | 4 / 4 | 2.73 | 6.42 | 1,111 |
| Rotated prior | 86 | 71 | 23 | 21 | 4 / 4 | 3.35 | 6.96 | 1,239 |
| Generic online | 86 | 71 | 23 | 21 | 5 / 5 | 2.32 | 6.42 | 1,229 |
| Ignore pending movement | 86 | 69 | 22 | 20 | 4 / 6 | 1.02 | 4.92 | 1,001 |

First six games means all 27 fixed approaches drawn from those games. Each movement statistic averages per-approach values over the shared prefix of 22–46 readings, across five axes. Count adjacent sign switches above .001 rad on both increments. Use requested changes for issued motion and encoder changes for measured motion. Jerk/speed is the ratio of RMS jerk to RMS speed in s⁻². Mean measured travel was 2.74 rad for FIFO, 2.77 for catch-up and 2.79 for online. The results file contains every paired contrast and hashes of issued commands.

**Three-interval stress.** On the same 24 first cues under 50 ms delay, FIFO returned 18. Clock, catch-up and online each returned the same 23, gaining five with no displacement and four after removing the strongest launch. Generic online returned 22. Mean measured jerk/speed was 882, 891, 1,274, 1,846 and 1,555 respectively. These openings were easier than later replies in the primary test. There is no three-interval result on later replies.

## What feedback learned

Fit a ridge model to 8,358 completed public [CL651](../cl651_fresh_motion/README.md) transitions. Regress each measured joint change on prior following error, previous measured change and the newly applied reference increment, in stride units. Scale donor evidence to 100 observations plus the generic ridge. The generic control starts with the ridge alone. The rotated prior cycles the five axes. Update only from completed receipts, in order of game and leg. Reset transient state at each cue and start each delay history separately.

The simple catch-up policy subtracts the latest queued reference from the undelayed proposed reference just after the new write lands, then clips to the joint rate limits. Clock instead shortens the decoder duration while retaining the original retrieval key. Feedback starts with catch-up and adds half the discrepancy between modeled on-time position and projected position immediately before landing. Cap that trim at .12 stride, fading from six to two ticks before the public forecast. Project only already committed writes. The stale control substitutes the latest measurement. No teacher, simulation state or future observation enters the action.

At two intervals, mean absolute pre-write position error was .00533 rad online versus .00815 extrapolating the latest movement and .02651 holding still on that arm's own history. Generic online also achieved .00533. Model errors are descriptive because actions differ. Online issued different sequences on all 93 approaches versus frozen. It traded one frozen win for one recovery. Online beat clock by one, tied after dropping the strongest launch and matched generic and catch-up on every legal grade. No evidence for promoting the learned response.

## Where the timing account falls short

A post hoc public command audit reconstructed all catch-up requests and verified their recorded hashes. The five applied references matched the undelayed path within 1e−10 rad for the remainder of each observed stroke by ticks 3–7, median four. On all nine displaced undelayed wins they matched at least 14.75 ticks before the decoder's predicted strike. All nine still touched the ball. Four had previously survived all five CL908 ball heights. Matching target angles cannot establish equal actual blade position or velocity. Compare physical contact quality and outgoing trajectories under delayed onset before relying on an earlier reference correction.

These isolated, correlated interventions do not measure complete games, previous-stroke recovery, bouncing, hardware behavior or qualification. Preserve the existing players.

## Reproduction

From the repository root in the native CL907 environment, with the camera dependencies available.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.queued_motion_trials
.venv/bin/python -m scripts.continual.queued_motion_audit
.venv/bin/python -m pytest -q tests/test_queued_motion.py
```

Main study 80.73 CPU seconds through output, including child compilation. Separate reference audit .42 CPU seconds. Shell timing including interpreter shutdown was 83.07 and .61 CPU seconds respectively. Ten tests passed. The protocol allows a partial roster at the CPU cap. The archived verification expects this complete run.
