# React before four images are available

[Plan](protocol.json) · [Code](../../scripts/experimental/tt1093_sparse_return.py) · [Evidence](summary.json)

Return to the six TT1092 drops. TT1095 changes the depth goal to avoid large vertical paddle motion during lateral correction. With that change alone the arm earned 14, 7, 7 and 17, 4, 5 bounces. All six ended early. The sparse update acts after two sightings, splits a flight at vertical motion inconsistent with predicted flight, estimates impact time between samples and fits gravity from six camera readings. That version earned 22+, 7, 22+ and 26+, 26+, 26+. A plus denotes a seven-second limit. All trials use the updated paddle clearance.

The sparse controller used capture time for flight tracking and arrival time in the restitution update. [TT1094](../tt1094_sparse_controls/README.md) tests the corrected convention separately and keeps the original as a named comparison. The result on the original six is developmental.
