# CL1563 · Reserving travel on the fastest joint did not extend play

[Protocol](PROTOCOL.md) · [Assignment](../../scripts/continual/ready_allocation.cjs) · [Active histories](../../scripts/continual/ready_allocation.py) · [Verification](../../scripts/continual/ready_allocation_score.py) · [Results](results.json) · [Tests](../../tests/test_ready_allocation.py)

**All four players tied on every release.** After the arm learned from a first movement, changing the distribution of the Ready correction gave no extra powered hits. Keep the original preparation. The change cost extra travel during preparation and two additional rapid measured turns during play.

## What could be changed without changing the requested inclination?

On installations 1 and 2 in [CL1555](../cl1555_flight_switch/README.md), the camera led to −5 and −14 counts on each of three pitch axes. Both the absolute and relative command limits remain 34 counts. That leaves 29 or 20 upward counts per axis. The actor can keep the total pitch while saving travel for the joint expected to contribute most rapidly to lift.

Use nominal vertical lever lengths from CL1071 times the three-read learned encoder displacement per unit request. Before each release allocate the negative pitch to the lowest products first. Keep the existing two preparation intervals and their bounds. During active play all players use CL1555 zero's joint and optical updates, with their own full feedback. Freeze the added calculation alone to the startup response or interchange its shoulder and elbow estimates. Neither the setup nor the contact law is an input.

On installation 1 the prior put all −15 counts on the wrist. The first movement taught a weaker elbow response. The next five preparations put the −15 on the elbow. On installation 2 the assignment was −18, −6, −18 throughout. Each history there matched the frozen calculation exactly. First releases matched the frozen calculation on both installations. This limits the evidence for learning to five changed later opportunities.

## Active comparison

Selected development panel on the CL1555 combined response with uniform exposures and irregular timestamps. Six releases then one hold per setup. From the second contact onward count consecutive hits with lift above 50 mm/s and rise at least 45 mm before expiry. Every player scored 4 and 5 hits by installation, median one. Attempt totals were 2, 1, 2, 1, 1, 2. None reached a second powered strike, four or eight. No activation on 155514 and 155522 in any arm, no grants on eight holds. At 35/40/45/50/55 mm the original and carried assignments both scored 12/11/9/8/7.

| Preparation | Ordinary contacts | Powered | Preparation ° | Issued speed / jerk per speed | Measured speed / jerk per speed | Rapid turns, issued / measured | Peak tail ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| Equal | 45 | 9 | 32.72 | 23.75 / 693 | 15.51 / 573 | 28 / 8 | 1.01 |
| Learned | 47 | 9 | 37.44 | 23.63 / 712 | 16.03 / 557 | 24 / 10 | 1.40 |
| Prior | 46 | 9 | 37.15 | 23.60 / 728 | 15.85 / 571 | 26 / 10 | .98 |
| Exchanged | 42 | 9 | 37.40 | 24.37 / 708 | 15.10 / 601 | 32 / 8 | .98 |

Speed in °/s and jerk/speed in s⁻², averaged across shared five-axis windows with 8.1 seconds total activity. Tail is measured travel over 133 ms beginning at the last active write. Preparation travel sums the issued paths over the 12 releases.

## More travel, little extra rise

Mean response-weighted available upward displacement increased from 13.60 to 14.92 mm. This linear estimate is for the early response. The maximum measured joint displacement converted to rigid face height by nominal CAD, relative to the release height, increased on average from 22.44 to 23.14 mm, including inactive releases. Mean second rise changed from 54.24 to 54.52 mm. On 155521, third lift went from −3 to 26 mm/s and rise from 22.2 to 25.9 mm. The extra travel still ran out early. See [CL1567](../cl1567_lift_timing/README.md).

An unchanged sum of references did not keep the physical face level. The mean release inclination in the mounted simulation went from 1.21° to 1.29°, reaching 2.52° on the first installation tested. Peak absolute wrist pitch offset at release rose from 1.12° to 1.44°. Through 200 ms all arms had 240 face, 231 side ball and 234 wrist ball detections among 240 side records. The [CL1538](../cl1538_arrival_posture/README.md) nominal CAD check at measured preparation and trace reads found no monitored pair within the 10 mm reporting horizon. Joint margin exceeded 37° and modeled static load stayed below 22% of rating. This checks sampled nominal geometry only. It cannot establish physical wrist or hand clearance, alignment with an actual grip or dynamic safety.

Across all eight histories the audit enumerated the preparation assignments, checked 1,003 active decisions and 8,128 actuator receipts, and reconstructed the law from 180 impulses. CPU including children was 180.97 s for generation and 22.75 s for verification, excluding inspections and tests. Reproduce from the repository root in a disposable checkout with the protocol and CL1555 present, CL1563 generated files absent, and one numerical thread.

```sh
python -m scripts.continual.ready_allocation
python -m scripts.continual.ready_allocation_score
python -m pytest -q -p no:cacheprovider tests/test_ready_allocation.py
```
