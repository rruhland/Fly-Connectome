# CL1079 · Paddle speed and incoming ball speed can be wrong in opposite directions

[Protocol](PROTOCOL.md) · [Evaluation](../../scripts/continual/paired_rebound.py) · [Results](results.json) · [Tests](../../tests/test_paired_rebound.py)

An independent review of [CL1074](../cl1074_paddle_crossing/README.md) found a second error hidden by an inaccurate paddle estimate. For the slow paddle, correcting hand speed for oscillation reduced the second-contact speed error from 87 to 31 mm/s. The forecast of the outgoing ball got worse, from 66 to 75 mm/s. The camera forecast of incoming speed was already low. Correcting both reduced outgoing error to 40 mm/s.

At the first provisional cue for the third contact, use the last predicted time of contact one and the current predicted time of contact two. Estimate the incoming downward speed as half the gravitational acceleration times that interval minus the estimated increase in height divided by the interval. Use the estimated blade displacement from [CL1049](../cl1049_empty_response/README.md) at contact two and assume the motion at passive contact one is negligible. Add the centered difference of that displacement to the original hand speed. Use only encoder samples already received. Preserve the original estimate of rebound ratio. The evaluator scores actual second and third contacts independently when present. No action changed.

## Evaluation on two other historical panels

| Panel and error | Observations / 40 | Original | Speed only | Incoming only | Both | Both, displaced fit |
|---|---:|---:|---:|---:|---:|---:|
| CL1052 launch, mm/s | 32 | 115.2 | 119.3 | 96.5 | 75.4 | 121.9 |
| CL1052 arrival, ms | 30 | 28.1 | 29.0 | 24.3 | 21.7 | 29.6 |
| CL1056 launch, mm/s | 34 | 119.4 | 112.2 | 101.7 | 74.9 | 110.8 |
| CL1056 arrival, ms | 33 | 27.6 | 29.5 | 24.4 | 22.2 | 26.2 |

The combined correction beat each alone on both panels. Pooled gains over the original survived omitting any one of the eight sessions. The first offers covered just two and three comparable launches respectively. On those CL1056 first offers, the incoming correction alone won. The displaced comparison uses a startup from another apparatus two slots away. Within each exploratory CL1074 paddle group, that displacement changes cameras and retains the same paddle type. There it made little difference. On mixed and rigid exploratory histories the incoming change alone also beat the combination. Historical data share simulation assumptions. [CL1080](../cl1080_relative_rebound/README.md) tests behavior independently.

Run `python -m scripts.continual.paired_rebound`. Python CPU 4.55 s for scoring.
