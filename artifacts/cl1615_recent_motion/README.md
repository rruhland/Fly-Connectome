# CL1615 · How much movement history helped?

[Protocol](PROTOCOL.md) · [Study](../../scripts/continual/recent_motion.py) · [Trajectories and scores](results.json.gz) · [Tests](../../tests/test_recent_motion.py)

**One previous activation plus immediate updates recovered 13 of 14 additional hits for capped and 16 of 17 for feedback.** The cumulative advantage of one hit each vanished when dropping one setup. Both gains from updating during the current activation were concentrated in the first two offers. Preserve a one-movement comparison on future tasks.

Repeat all [CL1614](../cl1614_transfer_filter/README.md) cases and require identical commands and scores for broad, fixed, reset and generic. Each actor has 144 offers, including 132 activations. They reuse 24 releases, two contact laws and three actuator changes. Each chronological group has six offers with the same actuator. Public feedback is regenerated from the player's own commands. Cameras, active permission and other axes use the historical stream.

Recent learns through the current movement. It starts each time with the last active movement learned independently from the original prior. Reset starts every time from that prior. Snapshot and latest delay access to the latest evidence until the next activation, accumulating every motion or keeping only the last. First learns from its first activation and freezes. Silent offers provide no examples. Frozen coefficient controls still receive the feedback motor's encoder features. Refit and check each active observer independently from the measured count changes. There were no runs of three.

| Memory | Capped hits / first / pairs | Feedback hits / first / pairs | Rapid turns capped / feedback |
|---|---:|---:|---:|
| Broad, updating | 105 / 19 / 19 | 102 / 18 / 19 | 41 / 43 |
| Recent, updating | 104 / 19 / 18 | 101 / 18 / 20 | 41 / 42 |
| Reset, updating | 91 / 19 / 21 | 85 / 18 / 20 | 30 / 29 |
| Generic, updating | 102 / 18 / 16 | 105 / 19 / 20 | 41 / 43 |
| Snapshot | 100 / 15 / 18 | 98 / 14 / 18 | 41 / 44 |
| Latest | 99 / 15 / 17 | 98 / 14 / 20 | 43 / 42 |
| First | 99 / 15 / 17 | 97 / 14 / 18 | 41 / 43 |
| Fixed | 67 / 15 / 16 | 65 / 14 / 16 | 30 / 30 |

First is the sum over 24 first offers per player, with eight per response. Against snapshot the cumulative actor gained four on those first offers for each player. Later it gained one on capped and none on feedback. Fixing the observer after a single exposure already gained 32 over fixed on each actor. Peak post-stop travel was 3.385 / 3.596° with broad, 3.476 / 3.615° with recent and 3.765 / 3.844° with reset.

Relative to recent the capped actor gained a pair only on 155530 rotated constant. Feedback gained singles on 155521 rotated constant and 155531 delayed combined and lost a pair on 155505 delayed combined. Removing setup three eliminates the capped margin. Removing either setup two or three eliminates the feedback margin. The longer memory failed the pair and setup requirements. Test unannounced changes of actuator next. Results cannot demonstrate retention of another skill, active-camera performance or physical readiness.

Run `python -m scripts.continual.recent_motion` with output absent and the public recordings referenced in CL1614 available. Recorded CPU 13.95 seconds.
