# CL735 · Earlier preparation helped some low returns

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/first_flight.cjs) · [Public observation loop](../../scripts/continual/first_flight.py) · [Scoring](../../scripts/continual/first_flight_score.py) · [Results](results.json)

**The combined change passed the behavior screen and missed the smoothness screen.** It gained four active pairs on four different releases, three on the slower camera, with no displaced pairs. Both learned and fixed pitch gave six sequences active from second through fourth. The cold table inverse got no pairs. Attribute the strongest difference here to preparing sooner. Check the simpler version in CL736. These are eight distinct offers, repeated on two clocks.

| Controller | Active second | Pairs normal / slow | Through fourth | All active | Best run | Near ready | Reversals |
|---|---:|---:|---:|---:|---:|---:|---:|
| Simple lead | 12 | 3 / 0 | 3 | 19 | 3 | 11 | 11 |
| Early only | 16 | 4 / 3 | 5 | 28 | 3 | 10 | 11.5 |
| Drift and pitch only | 14 | 3 / 1 | 3 | 22 | 4 | 10 | 11 |
| Both | 16 | 4 / 3 | 6 | 31 | 4 | 9 | 14 |
| Both with fixed pitch | 16 | 4 / 3 | 6 | 31 | 4 | 8 | 13 |
| Both with cold inverse | 4 | 0 / 0 | 0 | 4 | 1 | 13 | 3.5 |

Median release verification was 167 ms. No early or missed activations. With both changes, the first write moved from 367 to 267 ms and movement above 0.17° from 500 to 400 ms. The forecast was available a median 247 ms before second contact. Median second and third rises increased from 77 and 32 mm to 81 and 42 mm. The requested height was 160 mm. Mean radius at the fourth was 24.2 vs 24.8 mm. Median speed rose from 13.2 to 14.0°/s, jerk per speed fell from 656 to 645 s⁻² and late hold travel from 2.61 to 2.39°. Median reversals increased by three.

## Inputs and assistance

All variants use CL721 permission, the three-sample confirmed estimate, public goal and CL726 lead of 50 ms on provisional requests. At first approach, after encoder readings bracket the estimated crossing, the early variant uses a **supplied 0.8** relative rebound estimate until camera confirmation. That assumption is specific to the ball experiment. No programmed joint path or recursive simulated hits. The actor still issues bounded joint increments from the CL694 inverse. The cold control lacks that acquired inverse. The forecast cannot authorize or extend movement.

Drift-aware variants consume the CL732 horizontal estimates and the CL731 pitch and direction estimate. The fixed pitch control supplies +2°. The verifier reconstructs the additional observations from delivered detections before checking each motor result. All arms see their own rendered trajectory. Stationary starts, nominal geometry, a known ball size and normal-impulse assumptions remain. No physical, native or continual-learning success claim.

CL711 environment and Node. About 257.70 Python CPU seconds excluding Node.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.first_flight "$k"
done
python -m scripts.continual.first_flight_score
python -m pytest -q tests/test_phase_recall.py
```
