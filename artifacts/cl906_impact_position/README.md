# CL906 · Contact radius added little predictive value on the simulated paddle

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/impact_position.py) · [Results](results.json) · [Tests](../../tests/test_impact_position.py)

**Stop this correction.** A fresh review suggested that impacts near the edge might change how the ball responds to a given stroke. The position-dependent model improved mean vector error by 0.2% on one historical panel and worsened it by 0.2% on the other. Both missed the 10% requirement. The existing moving-surface model already uses position for surface velocity. This test concerns the additional dependence of normal and tangential coefficients on radius.

| Panel | Scored legal / fault | Elastic | Constant fit | Radial fit | Shuffled radius fit |
|---|---:|---:|---:|---:|---:|
| CL549 training sources | 394 / 73 | .5031 | .2357 | .2354 | .2359 |
| CL488 online | 95 / 7 | .4438 | .1730 | .1726 | .1737 |
| CL523 rolling | 42 / 7 | .4989 | .2556 | .2560 | .2565 |

Errors are mean Euclidean distances in m/s from estimated departure velocity using the fifth outgoing packet. Fits use public trajectories from the [CL549 extractor](../../scripts/continual/impulse_pairs.py) and kinematics. Each panel has 24 opening IDs disjoint from training for held evaluations. We counted only readable encounters with estimated radius ≤76 mm. This retained 467 of 593 training encounters, 102 of 122 on CL488 and 49 of 66 on CL523. Each held panel had 24 faults. Selection strongly favors readable returns. No conclusion about a real flexible paddle or the value of centering a shot follows.

## What ends the practiced online games in CL905?

| Grip and outcome | Shots | Actual paddle contacts | Estimated inside | Readable inside |
|---|---:|---:|---:|---:|
| Original, legal | 25 | 25 | 24 | 24 |
| Original, fault | 9 | 7 | 6 | 6 |
| Changed, legal | 40 | 40 | 40 | 40 |
| Changed, fault | 15 | 8 | 5 | 5 |

The scorer recorded eight own-half bounces, three long shots, two floor and two out endings after contact. Nine faults had no paddle contact, including two fixture contacts. The sensor assumed the stock kinematics even on changed grips. Eleven of 24 faults provided an in-disk fifth-packet estimate. A learning signal requiring that measurement alone would skip more than half the faults. The earlier impact reader in CL905 has different visibility requirements. These retrospective counts use event information only in the audit.

Run `python -m scripts.continual.impact_position` with the CL905 environment in a disposable checkout. Recorded CPU 2.68 seconds.
