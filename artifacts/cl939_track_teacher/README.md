# CL939 · The earlier window yielded no contacts

[Protocol](PROTOCOL.md) · [Teacher and native evaluation](../../scripts/continual/track_teacher.py) · [Results](results.json) · [Tests](../../tests/test_track_teacher.py)

Start at the CL937 first inward state. Grant the teacher the entire isolated post-bounce path at the native 480 Hz rate. Recheck all 202 earlier contact locations before fitting. For the early and usual regions of each track, try sixteen fixed times and two opposing pan initializations. Start from the straightened TT1065 arm oriented along the shoulder-to-ball direction. Fit the five approach rates, five contact velocities and departure flight duration with damped numerical least squares. Use the full command cap for travel and CL907 historical rates at contact. The fit uses an approximate body and flight model. Run the resulting smooth joint sequences under the normal native guard.

| Intended contact region | Nominal attempts | Attempts touching | Launches touching / 7 | Best cost touching / 7 | Legal | Stable |
|---|---:|---:|---:|---:|---:|---:|
| y > −1.30 m | 224 | 0 | 0 | 0 | 0 | 0 |
| −1.82 to −1.30 m | 224 | 26 | 6 | 2 | 0 | 0 |

Every movement was also tested after ±1 mm incoming height shifts. The numbers above refer to nominal contact and awards and the all-three stability test. The two initializations can converge. None supplied new demonstrations. The lower bound in [CL938](../cl938_reach_margin/README.md) omits movement and direction constraints, and a lower bound below the radius does not imply a feasible pose.

In a follow-up calculation, the minimum-cost earlier approaches requested steady shoulder lift of .043–.059 rad per control cycle. For each stored code this is the second displacement minus four times the second terminal rate, divided by the clock minus 5.5. The corresponding CL907 historical 95th percentile of five-cycle measured lift was .0265. That comparison suggests checking command tracking, clearance and aborts separately. It cannot establish a speed limit, or distinguish actual mechanical lag from the other sources of error. No use of privileged forecasts or teacher optimization during deployed control.

Run `python -m scripts.continual.track_teacher`. Recorded CPU 28.47 s.
