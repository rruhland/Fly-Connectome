# Transferred movement with live camera timing

[Protocol](protocol.json) · [Outcomes](summary.json) · [Controller](../../scripts/experimental/tt974_front_trigger.py)

The policy moves to the TT971 posture at the first public outgoing packet after the previous stroke. It observes the actual camera history. On the first fast incoming left projection with at most 24 controls left to y = −1.08 m, it plays the one earlier left movement. Otherwise it holds the preparation posture.

All four previously successful direct transfers activated. Three still worked, at shifts of +3, −2 and −1 relative to the hindsight start. A second +3 failed. No other activation on the nine other cases. The physical arrivals matched and the complete commands reproduced every event. This test uses the known practice cases and assumes the player has already elected to prepare for a low shot. It does not test open play.

Run the module with `run 0`, `run 1`, `run 2` then `report`.
