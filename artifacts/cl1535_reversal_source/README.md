# CL1535 · The additional rapid turns were mostly in the shoulder

[Protocol](PROTOCOL.md) · [Matched command replay](../../scripts/continual/stopping_reversals.py) · [Events](results.json) · [Tests](../../tests/test_stopping_room.py)

**The unfavorable reversal count under the locked exposure clock survives removing the simulated disturbance.** It shrinks from three extra turns to one. Uniform exposure loses its advantage under the opposite disturbance. Changing a stress parameter at fixed commands cannot tell us the real mechanism of a physical wobble.

Replay all commands from [CL1530](../cl1530_stopping_play/README.md), including warm motion and return to Ready, on the original actuator with the recorded polarity, then zero and opposite signs of the repeated reversal disturbance. Original measured angles reproduced exactly. Keep the same shared window for every player, defined by instant and base activity. Count pairs of reversals within three reads ignoring speeds at or below 3°/s.

| Exposure and disturbance | Base | Brake only | Immediate learning with brake |
|---|---:|---:|---:|
| Uniform, recorded | 29 | 23 | 21 |
| Uniform, absent | 27 | 22 | 22 |
| Uniform, inverted | 25 | 24 | 25 |
| Locked, recorded | 29 | 31 | 32 |
| Locked, absent | 28 | 28 | 29 |
| Locked, inverted | 26 | 26 | 28 |

Under the recorded polarity and locked clock, shoulder turns rose 7 → 10, elbow stayed 13, wrist 3 → 4, roll 6 → 5 and pan stayed zero. Five drops gained one turn each and 153020 lost two. Three increases occurred in setup zero. Without the disturbance the shoulder still gained two. Under uniform exposure the improvement was mainly at the elbow, 13 → 6. Including four additional reads moved uniform base / instant to 32 / 25 and left locked at 29 / 32. Those extra reads can include ongoing movement after one arm's earlier expiry.

No new feedback or trajectories were sent to a device. Run `python -m scripts.continual.stopping_reversals` with results absent.
