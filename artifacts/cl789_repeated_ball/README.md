# CL789 · One optical lesson predicted the next drop and misled the arm after a change

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/repeated_ball.cjs) · [Simulation](../../scripts/continual/repeated_ball.py) · [Audit](../../scripts/continual/repeated_ball_score.py) · [Results](results.json)

**Passed the pilot only.** Test four fresh histories of three drops at one restitution, three after an unannounced switch and three after restoring the original. Use .70 and .84 throughout each drop, starting in either order. Keep each history's camera, actuator and blade setup and vary release and recurrent settling among both signs and zero. No law, block, change, seed or rig identifier reaches the learner.

Both controllers learn from motion during each drop using [CL761](../cl761_common_lift/README.md) gradual. Save one extra number across drops for carry. At the first optical confirmation of the second contact forecast, subtract its provisional time and bound that change to ±2 camera intervals. Apply it once to the next provisional time. Revise the estimated vertical speed by half gravity times this difference and recompute effort. The new observation replaces the previous lesson. The original controller resets this extra memory. The initial trace in each history was identical, and every original trace passed replay under the prior controller.

| Subset | Median absolute time error, ms | Active 2+3 | Active 2–4 | Active hits | Hits 140–180 mm | End near Ready |
|---|---:|---:|---:|---:|---:|---:|
| First four, both | 28.6 | 3 | 2 | 12 | 8 | 1 |
| 24 repeats, original → carry | 27.8 → 7.0 | 15 → 15 | 8 → 11 | 65 → 67 | 26 → 27 | 2 → 3 |
| Eight changes, including returns | 21.8 → 51.3 | 5 → 3 | 3 → 3 | 20 → 15 | 12 → 10 | 1 → 3 |
| All 36 | 27.4 → 10.1 | 23 → 21 | 13 → 16 | 97 → 94 | 46 → 45 | 4 → 7 |

On repeats the four gains and one displaced win through fourth came from the rolled view. Net gains by history were +2, 0, 0, +1. One pair gained and one lost. Measured reversals per moving second changed from 15.31 to 15.45, jerk per speed from 660 to 623 s⁻² and path after expiry from 1.77° to 1.52°. All offers activated, none early. Across all offers the number with no active strike fell from six to five. The weaker ball produced exclusively negative lessons, the stronger exclusively positive. Starting law and actuator order were confounded. [CL790](../cl790_ball_controls/README.md) tests simpler explanations. [CL791](../cl791_ball_replication/README.md) breaks the order confound. [CL792](../cl792_transfer_clock/README.md) checks timing on unchanged impacts.

All timing errors here use the controller's own second contact and the field mae_ms denotes a median. Initial contact was passive. Assumed two-camera geometry, prior simulated tool responses and an existing optical estimator. Two seconds per offer. No waiting-only test, real deployment or active table retention. About 234.92 Python CPU seconds excluding Node. Use [CL775 environment](../cl775_launch_energy/README.md).

```sh
python -m scripts.continual.repeated_ball
python -m scripts.continual.repeated_ball_score
python -m pytest -q tests/test_repeated_ball.py
```
