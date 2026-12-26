# CL1267 · Matching commands exposed a shortcut

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/matched_recall.py) · [Results](results.json)

Replay quantized Desk 65 commands from rest on native and exchanged simulated arms, each quiet and with either disturbance sign. Recompute decisions with the same quantization on archived encoder readings. At two intervals the original CL1266 response criterion flagged **all eight recorded and all 48 simulated replays**. Changing only the arm never changed the decision. This distinguishes the command distribution in these histories and fails as evidence of a different arm. Removing 56 leaves every remaining replay flagged.

Count deemed unfamiliar. Each simulation column spans the three vibration conditions on eight repeated commands. Balanced covers 31 originally activated controls.

| Cue and intervals | Recorded | Native | Exchanged | Balanced |
|---|---:|---:|---:|---:|
| Response, 2 | 8 | 8 | 8 | 3 |
| Response divided by effort, 2 | 1 | 0 | 0 | 8 |
| Closest learned response, 2 | 8 | 6 | 0 | 0 |
| Response, 5 | 8 | 5–7 | 6–8 | 2 |
| Response divided by effort, 5 | 3 | 0 | 1–2 | 0 |
| Closest learned response, 5 | 8 | 8 | 2–6 | 3 |

The two empirical fits learn from the same early CL1251 movements by alternating prediction and nearest assignment. This exercise sets thresholds on the fitting data. Normalization loses almost all recorded evidence and matching fails on native replays. [CL1268](../cl1268_varied_response/README.md) changes practice and separates threshold calibration.

Run `python -m scripts.continual.matched_recall`. Python CPU 2.05 s excluding Node.
