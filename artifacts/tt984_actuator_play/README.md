# Transfer from earlier joint calibration to physical play

[Protocol](protocol.json) · [Scores](summary.json) · [Controller](../../scripts/experimental/tt984_actuator_play.py) · [Pulse runner](../../scripts/experimental/tt984_pulse.py) · [Reissue](../tt985_actuator_audit/README.md)

On TT905 historical assignments 12–23, change the five arm command channels by the first randomly registered [TT983](../tt983_actuator_reuse/README.md) factors, approximately 0.808, 1.111, 0.789, 1.034 and 1.151. Each player issues the same brief pulse before using the motor. Divide subsequent requested commands by estimated scale, clip, and track the reference using the estimated effective command. Only the external interface sees the real gain. Normal physics, identical limits on both sides of this mapping and independent online timing and skill memory in each player. Restore nominal gains at 24–26. Cap each start at three legal returns.

| Response estimate | Changed, out of 36 | Immediate losses in 12 | Restored, out of 9 |
|---|---:|---:|---:|
| Unit gain | 22 | 2 | 9 |
| Earlier movement inverse | 33 | 1 | 9 |
| Peak displacement divided by requested travel | 1 | 11 | 1 |

Earlier calibration saved one opening and extended five additional starts. The controller retained its performance through three short starts back on the original arm. Timing and skill memory differed across players by then. This experiment tests transfer to a particular command mapping under highly repeatable calibration conditions. It cannot establish long streaks, new physical bodies, or sustained retention. See [TT986](../tt986_actuator_switch/README.md) for other settings and a cheaper comparator.

The first invocation stopped before the opening because automatic recovery reacted to the pulse. The runner lets the pulse override recovery for its 18 intervals and checks the arm is outside active play. Use `python -m scripts.experimental.tt984_pulse 0` with slots 0 through 2 then `python -m scripts.experimental.tt984_actuator_play report`. The three players used 143 CPU seconds.
