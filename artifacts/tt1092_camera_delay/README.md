# Does delayed wrist feedback survive the switch?

[Plan](protocol.json) · [Code](../../scripts/experimental/tt1092_camera_delay.py) · [Evidence](summary.json)

Use the TT1064 spaced paddle under both TT1075 confirmation settings. The wrist camera now samples at 30 Hz. Measurements arrive 33 ms later and joint control continues at 60 Hz. The hardware observer triangulates no depth with a second camera. It uses the known ball diameter and calibrated projection. This is a simulation of one latency condition. No hardware latency was measured.

Neither form of the earlier TT1069 player survived the full seven seconds on any of six new drops. With capture timestamps the counts were 2, 4, 2 under worn and 2, 2, 14 under stiff. Using arrival time gave 5, 11, 5 and 3, 8, 6. Preserve those drops as failures. Both use only the table tennis fits before each release. Inputs, capture ticks, command tapes and separate physical audits are archived per trial. The camera digest covers the sampled images.
