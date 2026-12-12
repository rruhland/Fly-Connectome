# First wrist height test and failed alignment check

The [registered report](../../scripts/experimental/tt1297_height_pairs.py) stops on the first pair because it requires exact equality of the full first bounce record. Keep this check and the [protocol](protocol.json) intact. The original gate is unmet.

The [diagnostic](../tt1298_apex_check/diagnosis.json) compared all four pairs. Release and contact events matched exactly. The first different commands, indexed from zero, came at ticks 19, 19, 18 and 19, after launch. The only different first bounce field was gap. The [referee](../../scripts/experimental/tt1060_bounce_world.py) records maximum separation of ball and moving paddle through apex. The entire ball record including rise matched.

Across the first 15 credited rises per release, mean absolute error from 120 mm averaged 17.8 mm online and 39.3 mm frozen. All eight survived the seven-second cap. These results are descriptive. [TT1298](../tt1298_apex_check/README.md) enrolled a separate replication with the corrected measurement before seeing any of its outcomes.
