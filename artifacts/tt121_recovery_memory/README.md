# The previous stroke is already gone at the next opponent hit

On the centered TT107 arm, the requested motor posture is exactly
the settled home posture at all 632 recorded far contacts after
an own return. The requested joints at the learner's preceding
strike had a median maximum departure from home of 0.670 rad. At the
ensuing near bounce the median maximum requested departure is again
0.670 rad. These are actuator commands, not an inference of actual pose.
[Unchanged 96-point centered course](../tt107_continued_interception/README.md)

Exact-event headless replays on a seeded roster of 16 independent
launches measured actual native state on the first up to eight
exchanges per point. Across 78 matched transitions, at own contact
the largest absolute joint displacement had median 0.495 rad
and the fastest joint had median 2.582 rad/s. The subsequent
opponent contact occurred a median 0.965 seconds later. At that
contact the absolute joint error was never more than 0.509 mrad
from ready and the joint speed never exceeded 0.995 mrad/s. At
the near bounce the respective medians were 0.624 rad and
2.400 rad/s. Motion at that bounce was the new receiving motion,
not residual motion after the previous hit.
[All references and native body checkpoints](attained.json.gz)

## Does stock waste time after the first reliable picture?

On eight prespecified replays with ordinary exterior stereo, 37
incoming transitions supplied a full optical and command clock.
The first qualifying single inbound fit occurred a median 64.6 ms
after the far hit. The first issued reference deviating more than
5 mrad from home occurred after 85.4 ms. The first pair of distinct
fresh fits with compatible inbound velocities occurred after
122.9 ms. The stock command was already underway before that pair
in 35 cases, and started on the same control tick in two. None
waited even one tick after the confirmed pair.

The earliest single estimate is much less reliable than the pair.
Median speed-vector error was 2.72 m/s on the first single read,
1.18 m/s when the motor began, and 0.29 m/s on the confirmed
pair. Position error on motor start had a median of 4.2 mm but
a 155 mm worst case. A causal cue that made the earliest estimate
reliable sooner could still help. Merely removing idle time after
reliable evidence cannot. The two-fit admission is the same one
used in the TT113 optical-deadline diagnostic. All truth values here
are separate evaluator observations and did not affect issued motion.
[Exact optical clock replays](optical-clock.json.gz) · [Summary statistics](summary.json) · [Positive mechanism's optical deadline](../tt113_outgoing_families/README.md)

We close the recovery-only hypothesis. The observed own-stroke
state dissipates before the far hit, and the usual approach does
not sit at home after reliable public evidence. Deliberately
moving before the far hit is a different anticipatory action.
That would need a better causal prediction than another fixed
generic ready pose or an average expected next-ball height.
[Earlier fixed/encoder hub comparison](../tt56_postures/README.md) · [Earlier far-rebound preparation](../tt94_optical_rebound/README.md)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt121_recovery_memory run
python -m scripts.experimental.tt121_recovery_memory optical
python -m scripts.experimental.tt121_recovery_memory report
```
