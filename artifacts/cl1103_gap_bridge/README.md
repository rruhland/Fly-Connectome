# CL1103 · A table prior helped predict missing desk observations

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/gap_bridge.py) · [Results](results.json) · [Tests](../../tests/test_gap_bridge.py) · [Public Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65)

Learn the typical vertical curvature of a short flight from 183 outward crossings in CL909 at 60 Hz. The median was −436 ball radii/s² assuming a 20 mm radius and the public optical coordinates. At release permission use the last two observed ball-to-face gaps, measured in held ball radii, to issue a curve. Skip the next distinct frame and score at the second subsequent frame's stamp. No later mark enters that curve. Update apparent curvature from the observed prediction error, giving the initial prior the weight of one local observation. Reset between setups.

## Mean absolute gap error in ball radii

| Setup | Scored of offered | First, table prior | Later, carry | Frozen | Cold online | Gravity online | Constant velocity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recorded Desk 65 | 8/8 | 1.217 | .248 | .789 | .301 | .234 | 2.161 |
| CL1094 | 32/32 | .138 | .223 | .208 | .249 | .206 | 1.446 |
| CL1096 | 26/32 | .089 | .107 | .118 | .107 | .102 | 1.567 |

Only the third column measures first predictions. All other errors cover later attempts. CL1096 missed six starts. All scored real trajectories spanned about 64 ms of camera stamps, median 53 ms ahead of the decision. On the first real drop constant velocity missed by 2.781 radii and gravity by 1.023. The worst later error with carry was .720. On the seven later drops both gains over cold and frozen passed the screen and survived omission of the largest gain. The simulated setups did not reproduce both advantages.

**Starting with gravity and adapting did slightly better on the recordings.** Apparent curvature in the image depends on scale, perspective and face movement. This result demonstrates a use for experience and a stronger physical baseline. It does not demonstrate an advantage unique to table practice. The recorded activations were studied previously. This is offline camera prediction, with no change to permissions or movement. Test the time after reversal separately in [CL1104](../cl1104_turn_clock/README.md).

Run `python -m scripts.continual.gap_bridge` with the referenced commit available locally. 1.18 CPU seconds.
