# CL803 · Learned alignment recovered ten pairs on unfamiliar setups

[Protocol](PROTOCOL.md) · [Independent panel](../../scripts/continual/ready_replication.py) · [Verification](../../scripts/continual/ready_replication_score.py) · [Results](results.json) · [Ready mechanism and assistance](../cl802_learned_ready/README.md)

**The benefit of acquired calibration replicated. Continued updating tied freezing on active pairs and sequences through fourth.** Each arm started with no optical memory. Use four new seven-release histories, one held descent each. Camera roll was fixed within a history at +8°, −6°, −11° or +4°. Tilt changed among −2°, level and +2° without notice, with two visits to each after the first drop. Restitution .69, .76 or .83. Use revised Ready posture only after learning on the arm's own earlier releases. All arms took the same preparation interval. Keep the two-camera transfer assumptions of CL801, the public table prior, original waits and direct CL761 motor. Each simulated offer starts at rest. The first collision remains passive.

| Later 24 | Mean pitch error ° | Active 2 / pairs / through fourth | Active / in band | Zero active | Edge / settled / open | Ended near Ready |
|---|---:|---:|---:|---:|---:|---:|
| Reset | 1.33 | 18 / 6 / 5 | 39 / 12 | 6 | 15 / 4 / 5 | 5 |
| Freeze after first offer | .62 | 21 / 16 / 12 | 65 / 22 | 3 | 11 / 5 / 8 | 4 |
| Freeze after first usable flight | .54 | 22 / 16 / 12 | 66 / 23 | 2 | 12 / 4 / 8 | 1 |
| Continue updating | .54 | 21 / 16 / 12 | 63 / 22 | 3 | 14 / 4 / 6 | 1 |

Against reset the online arm gained 11 pairs and displaced one. Net by history was +4, +4, 0, +2. By tilt it gained six at −2°, lost one at level and gained five at +2°. Through fourth it gained eight and displaced one, leaving +4 after excluding the strongest history. The first four offers were identical and scored one pair and one through fourth with one missed release. On the next four the online arm got three pairs vs two reset. Across all 28, online scored 17 pairs and 13 through fourth vs seven and six reset. Best consecutive run was six for both. Zero new missed releases or premature starts. Each held descent remained still without permission or a memory change after preparation.

The frozen implementation in CL802 retained the first usable measurement. Release 80315 supplied no update. To implement the preregistered strict first-offer comparison, retain the empty initial statistic for that entire history. Its commands and observations are exactly the matched reset branch by construction. The three other histories use the first usable branch. Both results and the source of each history are saved. Continued learning traded one win for another on both pairs and sequences through fourth against strict first-only. No evidence here that continuing to adapt helps with a stationary camera.

Median arm path in preparation was 1.34° online, maximum 2.52°, maximum step .45°. The final six modeled intervals were stationary. After preparation, reversals per moving second rose from 15.15 to 15.92 online vs reset, jerk divided by speed fell from 625 to 608 s⁻² and median travel after expiry rose from 1.65° to 1.67°. These compare trials with different durations of motion. The terminal recovery deficit matters. The short trials do not test an automatic transition to the next initial pose. No real launcher, benchmark promotion, persistent physical operation or zero-shot calibration claim. Generation and final verification about 334.75 Python CPU seconds excluding Node and the additional 37.21 seconds for the initial first-usable analysis.

## Next tests

Separate a camera rotation from a new grip. Check transfer when the camera moves without notice and then returns to its old pose. Preserve and retrieve multiple vertical estimates only with observable evidence. Compare a reset, first-only, last-flight, broken correspondence and stationary-image shortcut on identical opportunities. Include partial arcs, loss of the first rise, waiting negatives, safety limits, full recovery, and terminal active table play. An unchanged vertical with a changed camera can cause a large incorrect preparation even if the blade is level.

## Reproduce

Use the [CL775 environment](../cl775_launch_energy/README.md) and the committed source records from earlier studies. Run from the repository root.

```sh
python -m scripts.continual.ready_replication
python -m scripts.continual.ready_replication_score
python -m pytest -q tests/test_ready_replication.py
```
