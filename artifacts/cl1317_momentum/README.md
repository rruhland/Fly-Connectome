# CL1317 · Learn coordinated motion through two lifts

[Protocol](PROTOCOL.md) · [Capture](../../scripts/continual/momentum_data.py) · [Starts](starts.json) · [Training](../../scripts/continual/momentum.py) · [Data](results.json)

**The learned feedback recovered three second hits on unexpectedly low rebounds. It lost two second hits elsewhere and two pairs.** The earlier controller remains stronger on total powered hits.

Train 30 coefficients by 24 rounds of elite selection among 96 proposals. Each pitch joint shares a function of the initial camera forecast, time remaining, commanded position, velocity, displacement relative to the other two axes and its early response estimated before the first write. The reward credits powered seconds and pairs plus continuous speed, rise, contact location and a penalty on command roughness. Limit pitch speed and changes of speed to eight counts each and preserve both position bounds. The two folds train on 15 or 16 active starts and test on the other rooms. After the initial forecast the training approximation holds the other axes to their recorded commands, uses the same stop time and freezes pitch seven intervals after the predicted second impact if still active. The approximation lacks visual revisions.

| Held rooms combined | Powered second | Consecutive pairs | Mean squared pitch second difference |
|---|---:|---:|---:|
| CL1296 recorded | 21 | 3 | 10.08 |
| Learned response input | 22 | 1 | 4.35 |
| Exchange shoulder and elbow input | 18 | 0 | 4.35 |

The 32 offers include one missed activation. The response swap tests association, with no isolation of continuing learning vs freezing after setup. The roughness comparison includes holds through the end and cannot establish smoother measured movement. Learned gains on 129606, 129612 and 129621 accompanied losses on 129613 and 129614 and lost pairs on 129604 and 129611. [CL1318](../cl1318_lift_reserve/README.md) checks how long new movement is useful.

Run `python -m scripts.continual.momentum_data` then `python -m scripts.continual.momentum`. Capture reproduced 281 contacts across 93 original and verification trajectories within 9e-14. CPU 43.87 s for capture and 9.01 s for training excluding compiler time.
