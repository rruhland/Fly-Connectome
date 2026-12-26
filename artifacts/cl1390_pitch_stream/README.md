# CL1390 · Replay one camera and body exchange at a time

[Protocol](PROTOCOL.md) · [Reader](../../scripts/continual/pitch_stream.py) · [Verification](../../scripts/continual/pitch_stream_score.py) · [Results](results.json) · [Offline kit](../cl1392_ready_kit/START.md)

The reader processes delivered marks, timestamps and pitch readings before receiving the issued command for that exchange. It reconstructs relative pitch increments through recovery using the [CL1389 local configuration](../cl1389_local_pitch/README.md). The next step uses the actual receipt. Motion learning takes effect at the following attempt. The pitch response profile can be saved and resumed across sessions. A separate actor still supplies activation and absolute limits. No device access.

Use the first four offers per room to build memory. After a JSON round trip and restart, all later outputs and final arm profiles matched uninterrupted replay. Compare every active decision on the 32 synthetic Ready exports and four holds per condition.

| Reader | Activations | Decisions expected / available | Relative proposals matching receipts | After simulator limits | Median / p95 CPU, µs |
|---|---|---|---|---|---|
| Local | 31 | 771 / 771 | 636 | 770 | 152 / 235 |
| Frozen | 31 | 781 / 781 | 728 | 781 | 142 / 665 |

No extra proposals. The outer absolute limits changed 134 local and 53 frozen proposals. They are applied by the evaluator for this comparison. Do not assume these limits or a known absolute pose on the real arm. The remaining local difference at exchange 14 of 138833 was one elbow count. The linearized blade velocity estimate gave a rebound ratio of .736705 vs .737087 for the simulator player's kinematic calculation. Both placed the event at the same time. No evidence that substituting this action leaves the ensuing flight unchanged.

Processing costs time only the proposal-producing observation step, including forecasting. Excludes image capture, processing raw frames, packaging marks, acknowledgement, motor IO and between-drop updates. Recorded times are CPU samples under shared load. Wall deadlines and physical performance remain untested.

Run `python -m scripts.continual.pitch_stream_score`. CPU 1.66 seconds. Tests in [test_pitch_stream.py](../../tests/test_pitch_stream.py) check causal ordering, restart, future mark changes, lost receipts, invalid cadence and preservation of earlier memory on malformed records.
