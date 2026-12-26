# CL1331 · What can ordinary play teach the motor?

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/startup_body.py) · [Results](results.json)

**Learning from earlier drops alone recovered 97 powered second contacts compared to 98 with the calibrated response input.** A frozen table-trained profile scored 86. These are 126 conditional simulations on 63 activated starts. Each of eight histories is separate.

| Early response supplied to the shared motor | First / 14 | Next / 16 | Rest / 96 | Total / 126 |
|---|---:|---:|---:|---:|
| Calibrated including normal preparation | 11 | 14 | 73 | 98 |
| Frozen table profile | 10 | 13 | 63 | 86 |
| Update after first drop only | 10 | 14 | 70 | 94 |
| Update after every drop | 10 | 14 | 73 | 97 |
| Update, swap shoulder and elbow | 10 | 9 | 28 | 47 |
| Generic equal response | 10 | 13 | 65 | 88 |
| Frozen profile from Desk 65 R7 | 8 | 8 | 47 | 63 |
| Desk 65 R7 plus updates | 8 | 9 | 62 | 79 |

Replay the updating CL1296 and CL1321 nearest histories. Convert each simulation to numeric Ready v3 fields. After a drop, fit the [existing joint profile](../cl1194_arm_profile/README.md) on measured changes and the commands from that activation alone, with memory carried between drops. Sum the first three weights per joint to condition CL1329 on the next activation. No extra movement is used for that input. Compare against the response learned with the startup movements and ongoing updates. Grip, timing and other preparation still use those movements. No claim of eliminating setup motion. Across both histories the updating profile gained 12, lost one vs frozen table, and gained three, lost none vs first drop only.

Use both .54 and .61 simulated responses at each start with optical prior .55. The actual pitch trajectory after activation changes in the simulator. Keep the recorded pan, roll, expiry and previous optical and motor evidence. The counterfactuals do not generate the next drop's lesson. One unactivated release yields no simulated score. The histories were used in earlier development. See the [closed-loop test](../cl1332_drop_body/README.md).

**A profile can help on the same arm and hurt on a different one.** On actual recorded R8 commands from attempts 51–58 the profile from R7 attempts 41–50 reduced first-five-interval joint change error to .0900° vs .1121° without R7 and .0919° with R7 held fixed. That profile transferred poorly to simulation. This is the same physical dataset as CL1239. Actual hardware performance of different commands is unknown.

Run `python -m scripts.continual.startup_body` with the public Git object available. Python CPU 4.45 s.
