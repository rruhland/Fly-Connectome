# A camera clock learned during complete games

**Median 16, no immediate failures, 707 legal returns on 24 historical starts.** Eight reached 30. The [105 and 159 command replays](VERIFIED.md) test the long streaks. The best fixed comparator remains ahead on the median. The TT615 assignments were already used for development and do not count toward fresh qualification.

## How a sighting changes a command

Six control periods after the incoming cue, estimate the time remaining to the receive line. Add a lag predicted from earlier flights. If the estimate reaches 14 periods, the ordinary 20-command movement risks ending too soon. Switch to a movement learned from all phases of earlier demonstrations. It refreshes the next drive from each new sighting until committing to a ten-command finish. Otherwise keep the original phase-specific drive. Encoder feedback turns each drive into five joint rates with the gripper fixed. Both paths use the earlier bounded height correction. No planner, backpropagation or simulator state enters a decision.

The [TT774 clock](../tt774_optical_lag/README.md) starts empty on top of the trained [TT766 motor](../tt766_continuous_drive/README.md). Each award allows one update using a later inbound camera estimate as the target. Successes have weight one and faults weight four. Clearing memory at each arm fault removes the effect of the last fault before it can affect another choice. The wins-only comparison isolates that effect while carrying prior successes.

| Controller | Median | Compact | Lateral | Returns | Zero | ≥30 | Best |
|---|---:|---:|---:|---:|---:|---:|---:|
| TT756 ordinary movement | 7 | 12.5 | 4.5 | 317 | 2 | 4 | 55 |
| No clock updates | 11 | 16 | 7 | 393 | 1 | 4 | 84 |
| Reset on arm failure | 11 | 16 | 7 | 403 | 1 | 5 | 84 |
| Carry wins only | 14 | 17.5 | 7 | 553 | 0 | 7 | 105 |
| Carry wins and mistakes | 16 | 24.5 | 7 | 707 | 0 | 8 | 159 |
| TT768 fixed slow trigger | 18 | 24.5 | 13.5 | 766 | 0 | 7 | 159 |

Relative to reset, carry changed the movement in four games. The first changed stroke saved two former faults, kept one success and failed once in both. Three games improved and none shortened. Against wins only, the first changed stroke in the only differing game saved a fault. This one game accounts for the entire 154-return difference. Against the fixed trigger, carry lost two former successes on matched first changes. Three games improved and five declined. Carry used the slow motion 19 times and earned 14. [TT776](../tt776_clock_transfer/README.md) measures timing accuracy and retention on shared observations.

TT478 answered **706/707 (99.86%)**. Its one miss preserved the count across the next serve. Only an arm failure closed each streak. Of 731 incoming offers, 213 were left, 300 central and 218 right. Measured receive x spanned −0.301 to 0.351 m, height 0.864 to 1.079 m and speed 2.54 to 5.17 m/s. These ranges describe observed play and do not certify coverage of every reachable shot. The 24 faults included nine on the arm's own half, five floor, five out, four long and one fixture contact. Five were on the slow movement. The lateral median remains the main measured gap.

## Cost and reproduction

Recompute all causal windows and updates on matching native records. Reuse a whole record only if every selected command and movement activation matches for the entire game, with the same assignment and unchanged outside controller. Discard speculative updates and rerun the complete game on any discrepancy. All roles start with an empty timing model. Carry reused 18, reset 21, wins only 22 and no learning 22. These runs cost 368.8, 117.1, 165.9 and 49.8 CPU seconds respectively, excluding original simulation, audit and extra witness checks. Reuse can depend on which other roles have finished. The separate live rerun checks the longest reused trajectory from its start.

Use the pinned protocol and models from the repository root with `PYTHONPATH=.:src`, `MUJOCO_GL=egl` and one BLAS, OpenMP and LP thread per worker. Existing game files are checked and resumed. The audit recalculates command windows, memory, awards, first differences and score accounting. The attribution and witness checks were added after seeing the results.

```bash
for role in carry reset positive analytic
do
    .venv/bin/python -m scripts.experimental.tt775_online_clock "$role"
done
.venv/bin/python -m scripts.experimental.tt775_audit
.venv/bin/python -m scripts.experimental.tt775_attribution
.venv/bin/python -m scripts.experimental.tt775_live 18
.venv/bin/python -m scripts.experimental.tt775_witness 4
.venv/bin/python -m scripts.experimental.tt775_witness 18
```

[Protocol](protocol.json) · [Results](summary.json) · [Learner](../../scripts/experimental/tt775_online_clock.py) · [Audit](../../scripts/experimental/tt775_audit.py)
