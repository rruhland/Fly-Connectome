# CL730 · Repeated tilt pushed the ball off the same edge

[Protocol](PROTOCOL.md) · [Physical accounting](../../scripts/continual/departure.py) · [Scoring](../../scripts/continual/departure_score.py) · [Results](results.json)

**Look at the orientation during the rise.** All 208 saved CL726 and CL729 trajectories reproduced the recorded writes, collisions and endings. There were 96 active second-and-third pairs. Of the 88 subsequent edge losses, 80 had greater offset along the shaft than across it. In 77 the cumulative shaft displacement from collisions exceeded that from the initial drift. Removing the collision contributions from the horizontal projection puts 78 within 76 mm. This arithmetic holds times and commands fixed and does not establish actual saves.

| After a pair | Pairs | Edges | Mostly along shaft | Greater collision contribution | Projection inside without impulses |
|---|---:|---:|---:|---:|---:|
| CL726 reset | 5 | 5 | 5 | 5 | 4 |
| CL726 simple lead | 9 | 6 | 6 | 5 | 5 |
| CL726 online | 9 | 9 | 9 | 9 | 8 |
| CL729 reset rigid | 15 | 15 | 12 | 10 | 15 |
| CL729 reset flexible | 2 | 2 | 1 | 2 | 2 |
| CL729 lead rigid | 20 | 20 | 17 | 17 | 17 |
| CL729 lead flexible | 4 | 4 | 3 | 4 | 3 |

The table shows focal conditions. The overall total includes the remaining four CL726 controls. All are repeated conditions on 24 independent seeds, with 16 distinct seeds represented in the 88 edge losses. The CL726 online count across all starts was 15 edges and one settlement. This corrects the earlier report. On 15 active seconds the next two median changes of shaft velocity were −61 and −137 mm/s. On that body all three pitch axes contribute to raising the blade and tip it together. A local calculation at Ready gives roughly 2° of rotation in 10 mm of vertical displacement for the original velocity direction. Constraining the sum of pitch rates to zero would also lose much of the lift.

At each crossing account for initial offset, launch velocity × time, each collision velocity change × remaining time, ball repositioning at impacts, movement of the paddle center and the projection onto its plane. The sum agrees with the observed horizontal tangent displacement to 1e−10 m. Only the evaluator sees these components. The first available simple horizontal slope over the CL718 side window had median absolute errors 7.8 and 6.8 mm/s before second and third vs 28.1 and 63.9 predicting zero. Direction was correct on 137/137 and 170/170 above 20 mm/s. Repeated trajectories share prefixes. Across-axis information was absent from the actor. Independent review by tilt_solution and drift_observability. No native or physical intervention.

CL711 environment and Node. The final replay used 34.07 Python CPU seconds excluding Node.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.departure "$k"
done
python -m scripts.continual.departure_score
python -m pytest -q tests/test_departure.py
```
