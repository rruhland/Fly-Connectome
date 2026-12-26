# CL1177 · Use the first predicted contact for joint movement

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/opening_drive.py) · [Direct motor](../../scripts/continual/opening_drive.cjs) · [Replay](../../scripts/continual/opening_drive_score.py) · [Results](results.json) · [Tests](../../tests/test_sustained_motion.py)

Use the existing optical estimate of the falling ball's deadline and effort until the first expected contact passes. The same learned joint model then pursues the next bounce. No earlier start permission, added trajectory or simulator input. Replay checks the deadline and the matching observations through the first divergent output on the initial drop. Development on the [CL1175](../cl1175_soft_mount/README.md) setups.

| 32 releases | Median opening velocity mm/s | Powered first | Powered second | Both | Second and third powered | Powered hits | Preparation flags / 36 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wide | −18 | 0 | 14 | 0 | 1 | 15 | 7 |
| Drive | +20 | 2 | 6 | 1 | 2 | 10 | 10 |
| Drive with motor frozen after setup | +19 | 2 | 4 | 0 | 0 | 6 | 10 |

Two missed starts per controller, no held activations, median run zero. Of 30 drive starts, 29 had a joint prediction before first contact. Median lead was 43 ms. Only 117534 and 117535 powered the opening, both with over 70 ms lead. Neither was the first drop of an installation. The weakest rebound still had zero powered hits. On those observed second contacts, median upward speed was −3.5 mm/s vs an estimated 217 mm/s needed.

Updating the motor earned four extra hits vs freezing across two installations but added preparation flags on 117505 and 117529. Against wide, drive lost eight previously powered seconds, raised matched rapid turns from 2.19 to 2.76/s and raised jerk per speed from 693 to 832. Keep this as a timing diagnostic only. [CL1178](../cl1178_frame_age/README.md) tests camera timing.

Run `python -m scripts.continual.native_batch opening_drive 0 1 2 3` then `python -m scripts.continual.opening_drive_score`. Generation 289.07 and replay 79.88 Python CPU seconds.
