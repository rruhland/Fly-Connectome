# One matched save from an early elbow release

**Keep the incumbent.** On 12 new paired starts, adding the [elbow release](../tt1702_elbow_timing/README.md) gave one matched save and no immediate losses. The median fell from 2.5 to 2. The gate required two matched gains and no median reduction.

| Fresh TT1366 games | Incumbent | Elbow release |
|---|---:|---:|
| Scores in enrollment order | 2, 3, 1, 3, 2, 2, 2, 3, 4, 4, 2, 3 | 2, 3, 1, 3, 2, 2, 2, 2, 4, 8, 2, 2 |
| Legal returns | 31 | 33 |
| Opponent replies | 31/31 | 33/33 |
| Fast wings returned by side | Left 0/2, right 2/7 | Left 1/3, right 3/6 |
| Crossings returned at receive line | 3/8 | 5/10 |
| Multiple changes at bounce | 11/20 | 13/24 |
| Consecutive multiple changes at bounce | 2/6 | 4/9 |
| Deep bounce returns | 0/1 | 0/1 |
| Brush fallbacks | 0 | 1 |

Each arm started from the same TT994 memory and kept its own ordinary online updates. The additional elbow rule was fixed after earlier practice. Only earned fast wings could activate it. Serves were unpaid and only arm failures ended streaks. All 9,453 controls passed native command replay. The first changed command in each of eight games had the same prior actions and observations, and the specified elbow change. Seven had the same immediate outcome. The save on 7346 earned four additional returns including that one. Two other streaks each lost a later return. Subsequent shots can differ because the opponent responds to the actual strike. The coverage counts above describe different realized trajectories.

## Why the isolated test missed the save

[TT1706](../tt1706_elbow_replay/options.json) checked all nine fast wings of the original games and retained both the onset and +6 physical snapshots for all 31 replies. The frozen command tape agreed on seven of eight matched outcomes. On 7346, the release alone hit the ball too low. In the live game, the controller also reduced the normalized elbow increment from +0.800 to +0.503 at control 12.

[TT1707](../tt1707_feedback_split/summary.json) replayed 128 combinations of the changes between these two sequences. Independently toggle the elbow release on controls 9–11, then the elbow and all other joints separately at 12, 13 and 14 onward. In this selected case, exactly 32 returned legally. All and only those combinations used both the early release and the later elbow adjustment at 12. These are diagnostic substitutions of recorded commands. The learner never sees the alternative outcomes.

| Native reissue | Exit velocity x, y, z in m/s |
|---|---|
| Original | 0.48, 0.49, 4.43 |
| Release with subsequent commands fixed | −0.46, 4.70, 1.29 |
| Release and changed elbow at 12 alone | −0.32, 4.28, 2.40 |
| Live release with feedback | −0.33, 4.29, 2.38 |

On this shot the earlier movement and the response to the new body state worked together. Test future release practice with refreshed joint feedback before taking isolated scores as evidence for promotion. This is a small development panel with limited exposure to deep balls.

[Sealed plan](protocol.json) · [Live reader](../../scripts/experimental/tt1703_live_elbow.py) · [Audit](../tt1704_elbow_audit/summary.json) · [Command substitutions](../../scripts/experimental/tt1707_feedback_split.py) · [Tests](../../tests/test_tt1700_elbow_release.py)

With the enrolled files in place, verify the existing runs in separate interpreters.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
.venv/bin/python -m scripts.experimental.tt1703_live_elbow verify prior
.venv/bin/python -m scripts.experimental.tt1703_live_elbow verify fixed
.venv/bin/python -m scripts.experimental.tt1704_elbow_audit
.venv/bin/python -m scripts.experimental.tt1706_elbow_replay grade 2
.venv/bin/python -m scripts.experimental.tt1707_feedback_split run 0
```
