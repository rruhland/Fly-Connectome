# CL1042 · A timing lesson carried between histories

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/flight_duration.py) · [Results](results.json)

**On existing simulated trajectories, multiplying the remaining time by 1.120 improved both forecasts.** Learn that factor from 1,126 readouts with delayed visual feedback on CL1012. These are correlated readings from 48 drops. Reconstruct changes of direction from delivered camera heights with CL1022. Use ordinal agreement within two ticks and the existing estimated camera age. Fit a slope through the origin from predicted remaining time to the residual. The correction tends to zero near expiry. The evaluator alone sees actual contacts.

| CL1029 later prediction | Comparable | Original | Transferred | From zero online | Transfer then update |
|---|---:|---:|---:|---:|---:|
| First provisional third | 33 | 32.57 | 19.28 | 21.52 | 19.07 |
| First confirmed third | 33 | 24.42 | 12.99 | 15.74 | 13.66 |
| Lower flexible provisional | 9 | 40.73 | 21.83 | 26.83 | 22.10 |
| Lower flexible confirmed | 9 | 23.89 | 15.03 | 17.70 | 15.38 |
| All comparable later readouts | 1170 | 26.86 | 19.34 | 21.16 | 19.73 |

Mean absolute error in ms. 1,065 later readouts received labels and none referenced an absent contact ordinal. Same ordinal does not guarantee correct association. First drop comparable readouts fell from 18.89 to 14.64 ms with transfer. Further updates using one source session of prior mass were mixed. Use the frozen estimate for [CL1043](../cl1043_duration_play/README.md), keeping online reacquisition as a control. The sessions share a simulation family. No independent claim of a physical law, a new skill or an improved motor.

Run `python -m scripts.continual.flight_duration`. About two Python CPU seconds.
