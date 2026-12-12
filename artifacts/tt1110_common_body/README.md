# Is there value in longer practice with the table tennis camera?

[Protocol](protocol.json) · [Results](summary.json) · [Controller and setup](../../scripts/experimental/tt1110_common_body.py)

The same opaque bracket, 134° camera and corrected gripper geometry from [TT1059](../tt1059_shared_calibration/README.md) stay on the arm. During table tennis practice, paired images and encoders estimate the installation angle. Thereafter only the wrist is available. Each drop starts with table tennis estimates. The [depth controller](../tt1095_depth_feedback/README.md) adapts within each drop. A plus denotes survival to the seven-second limit at 60 Hz. These are fresh releases under previously tested physics.

| Practice | Angle error | Worn | Stiff | Survived |
|---|---:|---|---|---:|
| Initial estimate | 18.52° | 1, 1 | 1, 1 | 0/4 |
| Two prefixes, 31 pairs | 0.342° | 18, 7 | 21, 23+ | 1/4 |
| Eight prefixes, 102 pairs | 0.035° | 21+, 13 | 23+, 23+ | 3/4 |

Reissue checked every count and the adjacent clearance. The pilot passed its rule for replication. [Eight further releases](../tt1111_optical_reuse/README.md) reversed the advantage of longer calibration. Practice helped with an initially unknown mounting angle. Precision alone gave no dependable gain in survival.
