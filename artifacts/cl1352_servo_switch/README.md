# CL1352 · Recall response functions across three environments

[Protocol](PROTOCOL.md) · [Memory](../../scripts/continual/servo_switch.py) · [Score](../../scripts/continual/servo_switch_score.py) · [Data](results.json)

Each of four streams alternated three public [table openings](../cl930_pace_games/README.md), four simulated [fixed-grip drops](../cl1350_hold_success/README.md), ten public Desk 65 movements, then three new openings, four new drops and the eight remaining physical recordings. All 24 table openings enter once. **The same 18 Desk 65 records recur under four preceding histories.** An opening uses at most 120 observations from the first point. Reconstruct issued commands and verify them against the next reference. The predictor sees only the three relative pitch joint positions and commands up to the current time. It knows when a recorded trajectory begins. Stream changes are hidden.

Predict the next change with a fresh learner from the broad table prior, a persistent pool and archived one-trajectory regression weights, sharing current features. Split mass equally between available groups, then reweight by earlier prediction errors on the current trajectory. Keep past models intact. Other controls include fixed table weights, the same mixture without error weighting and a separate learning model for each known identity.

Mean absolute error in degrees. Each stream averages all transitions within a block before averaging across the four histories.

| Block | Recall | Reset | Pool | Uniform | Fixed | Identity supplied |
|---|---:|---:|---:|---:|---:|---:|
| Table | .08270 | .10084 | .08290 | .08695 | .10932 | .08290 |
| Simulated bounce | .04012 | .04937 | .06213 | .05255 | .06404 | .03628 |
| Recorded arm | .11325 | .13136 | .12799 | .11575 | .13750 | .10014 |
| Table return | .07289 | .10978 | .07036 | .08609 | .12424 | .06798 |
| Simulated return | .03548 | .04758 | .05324 | .04531 | .06343 | .02663 |
| Recorded return | .09560 | .12019 | .10808 | .09951 | .11810 | .08216 |

The first hardware recording was slightly worse than reset (.1108 vs .1089). Pooling beat retrieval on table return. Recall improved recorded return against pooling in all four histories. Absolute errors on those physical movements were higher than the stronger [joint-state learner](../cl1315_body_choice/README.md) with known session boundaries. Use that stronger model for [the next test](../cl1354_infer_body/README.md). No new play or hardware trial. Rebuild using `python -m scripts.continual.servo_switch_score` with the pinned real-bouncing commit available locally. CPU 3.29 s.
