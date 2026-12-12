# Independent replay of the actuator switching experiment

[Protocol](protocol.json) · [Results](summary.json) · [Code](../../scripts/experimental/tt987_switch_replay.py)

For every [TT986](../tt986_actuator_switch/README.md) point compute the effective arm commands independently, apply them on a separate court and require the same calibration history and event digest. Check the alternating legal return sequence, serve exclusion, arm faults and clearance. All 66 point tapes matched. All 18 starts had identical opening arrivals between players, including replacement serves for the two starts where the opponent initially missed. Minimum signed clearance was 14.97 mm over 133,507 samples. This verifies the physical command paths under the changed interfaces. The limit of three legal returns still applies.

Run `python -m scripts.experimental.tt987_switch_replay run 0` with slots 0 to 2 then `report`. Total 273 CPU seconds.
