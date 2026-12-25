# CL1052 · Flight corrections improved later hits on two setups

[Protocol](PROTOCOL.md) · [Sessions](../../scripts/continual/blade_sessions.py) · [Verification](../../scripts/continual/blade_sessions_score.py) · [Results](results.json)

Four simulated sessions each had a single 3.67 s empty calibration, ten supervised drops and a held descent. Compare two independently evolving visual memories. Both update during play. On receipt of a lesson, one associates a wrist view with a correction measured from flight. Its control stores its own estimate instead. This keeps the opportunity to recall a similar view. Seventeen of 33 measured lessons followed drops that failed to earn a pair. Startup also estimated vibration, logged only. The blade response affected images and collisions.

| Outcome | Measured | Own estimate |
|---|---:|---:|
| First drops, active contacts two and three | 2/4 | 2/4 |
| Later pairs | 14/36 | 10/36 |
| Later through contact four | 11 | 7 |
| Later active hits | 76 | 65 |
| Later hits reaching the 140–180 mm band | 19 | 7 |
| Later missed starts | 5 | 5 |
| Preparation motion flags including held offers | 3 | 2 |

All four initial traces agreed exactly between conditions. Two missed the start. Median longest active run later was one for both. Initial contact is passive. Two seconds of play can censor runs. Neither policy produced an early write or activated on a held offer. These supervised trials cannot establish release safety. No table-only pretraining contrast or hardware test.

**The gain depended on the setup.** Later pair differences in slow, mixed, fast and rigid sessions were 0, 0, +3, +1. No prior pair was lost. Removing the largest single gain left seven extra hits. Removing the best session left three fewer. Grip and wrist configuration changes to previously unseen combinations gave two pairs each on eight drops. Restorations gave three versus two. In the last two drops per session with starting grip, lens and rebound restored, both made four pairs and 23 active hits. The external view and delays could still differ. Each response was tested with a different setup so attribution to mechanics alone is unwarranted.

In common movement windows, rapid turns fell from 3.05 to 2.49/s and total turns from 15.75 to 15.37/s. Median jerk per speed fell from 720 to 715. Movement while preparing the hand failed the separate screen. Keep the learning result provisional. See [CL1054](../cl1054_settle_prediction/README.md) for a separate timing diagnostic.

Run `python -m scripts.continual.native_batch blade_sessions 0 1 2 3` then `python -m scripts.continual.blade_sessions_score`. Replay checked camera estimates, commands, feedback, continuous drive and session state. First generation stopped on a missing oscillator frequency property. Applied the rig frequency multiplier to all modes before regenerating. Completed Python work 499.73 CPU seconds, excluding the interrupted launch and Node.
