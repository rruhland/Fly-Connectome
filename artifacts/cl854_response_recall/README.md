# CL854 · The arm recognized its earlier response but lost an active pair

[Protocol](PROTOCOL.md) · [Response memory](../../scripts/continual/response_recall.cjs) · [Actuator](../../scripts/continual/recall_plant.cjs) · [Runner](../../scripts/continual/response_recall.py) · [Verification](../../scripts/continual/response_recall_score.py) · [Records](results.json) · [Checks](../../tests/test_response_recall.py)

**Stop this version of recall.** It gained one run through fourth over learning from the current preparation alone, but lost a second-third pair and raised post-stop excursion. Pooling previous responses without separating them achieved the same pair and fourth counts. Reassigning earlier pitch responses to the wrong joint retained the missing pair. No benefit to early play from choosing among past experiences on return.

## Two histories of changing actuator response

Six visits, two releases and a wait on each. One stream uses the [CL845](../cl845_clock_replication/README.md) shoulder and elbow response functions, exchanges them for one visit and then restores them. The other starts with those functions exchanged. Every visit changes camera timing, view, room and other conditions. The learner gets no setup or switch ID. Both histories start with visual tilt estimation at a nominal grip, a supervised adjustment with no ball and the [CL844](../cl844_ready_clock/README.md) camera learning rule. Each offer restarts mechanically and only receives its own prior records. The carried views, issued movements and encoder responses include misses and waits. For scoring later offers the earlier observation window always ends at two seconds.

All arms missed 85402 and 85416, with no early or waiting activation. A pair requires active second and third impacts, fourth adds the next. Each visit column shows pairs / fourths out of four.

| Pitch estimate | First | Switched | Restored | Active second | Pair / fourth | All active / 140–180 mm | Open at 2 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Start at permission | 3 / 2 | 4 / 3 | 2 / 1 | 9 | 9 / 6 | 35 / 10 | 5 |
| Learn from current preparation | 3 / 2 | 4 / 3 | 2 / 1 | 9 | 9 / 6 | 34 / 12 | 5 |
| Pool all prior motion | 2 / 2 | 4 / 4 | 2 / 1 | 10 | 8 / 7 | 37 / 11 | 6 |
| Recall | 2 / 2 | 4 / 4 | 2 / 1 | 10 | 8 / 7 | 36 / 12 | 5 |
| Recall with axes rotated | 3 / 2 | 4 / 3 | 2 / 1 | 10 | 9 / 6 | 35 / 9 | 5 |
| Fixed from 18 CL834 releases | 2 / 2 | 4 / 2 | 2 / 1 | 10 | 8 / 5 | 31 / 5 | 4 |

The pair lost on 85411 and fourth gained on 85413 account for the early differences against current preparation and rotated recall. Removing the favorable visit erased both extra active hits vs reset. Fixed lost fourth on 85404 and 85405 vs recall. A static pitch fit from earlier simulation, successful on [CL851](../cl851_response_controls/README.md), now faced a change of body response. These are different rosters. The totals cannot isolate the effect of the switch alone. Do not treat open runs as complete.

## When past experience mattered

Store separate eight-tap regression statistics from public issued changes and 4096-count measurements. A clean learner and each available prior start independent fits, discarding ongoing velocity across restarts. Give the fresh fit half the probability and split the other half among previously excited episodes. At each reading compare the three axis innovations under each model before updating it. Use a four-degree Student t score with scale 1.5 encoder counts times the square root of one plus feature leverage. The weighted mean of the updated response coefficients drives the current direct joint decision. No batch replay of saved movements inside the actor. The verification independently reconstructs every supported fit and mass by dense linear solves and checks camera histories, commands, physical motion and outcomes.

At the first switched release in each history, the largest weight after preparation was on fresh learning (.458 and .409). By the second release on the new actuator the immediately preceding release received .786 and .653. On restoration 85407 and 85408 ended with .999 or more and .979 on 85401. On 85417 the weight on 85410 grew from .466 to .996. Late recognition cannot retroactively help an early strike. Recurring noise, apparatus clocks and rapid changes of direction can also bias the fit.

## Smoothness and verification

First-window measured jerk per speed was 563 vs 542 resetting each offer and 556 pooling. Reversals per moving second were 15.47 vs 16.51 and 17.71. Only 85407, 85410, 85411 and 85417 had shared expiry windows across all six arms. Over the following 500 ms, recall had .146° median excursion and two reversals vs .083° and one for reset, .102° and two for pooling. Motion uses assigned stress and the same-command quiet comparison in the records. These are simulated responses. An actual settling time remains unknown.

Use [CL845 dependencies](../cl845_clock_replication/README.md). Run `python -m scripts.continual.response_recall calibrate`, `python -m scripts.continual.response_recall issue`, `python -m scripts.continual.response_recall_score` and `python -m pytest -q tests/test_response_recall.py`. The [CL853 cache](../cl853_exposure_cache/README.md) is scoped to one offer per worker. About 363.43 Python CPU seconds excluding Node and tests. Static uses additional desk training, other arms retain the table motor and synthetic calibration. No pure table transfer, active table retention or hardware claim.
