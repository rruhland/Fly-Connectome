# CL1095 · The camera view differs even before the first low

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/activation_view.py) · [Results](results.json) · [Public Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65)

Use [CL1081](../cl1081_desk_coverage/README.md) optical landmarks. For each activation compare the first mark at its read with the first two apparent minima in ball-to-face gap. Signed approach is change in horizontal ball-to-face distance up to the first low. Signed drift is change from first to second low. Values are medians, using the held ball radius in the image as scale. Times refer to host frame stamps.

| Source | Paired lows / activations | Activation gap | First low, ms | Approach | Drift | Interval, ms | Rise |
|---|---:|---:|---:|---:|---:|---:|---:|
| Desk 65 | 8/8 | 9.85 | 114 | −.55 | 2.41 | 224 | 2.19 |
| CL1082 local | 24/26 | 7.72 | 80 | .44 | .56 | 224 | 2.15 |
| CL1086 early | 26/26 | 7.70 | 80 | .55 | .91 | 224 | 2.22 |
| CL1094 carry | 32/32 | 7.84 | 81 | .11 | .09 | 272 | 3.84 |

Only two, four and zero of eight desk activations respectively had a simulated counterpart within 32 ms interval and one radius each in rise and drift. Requiring adjacent valid minima retained the difference in approach direction. The simulated time from authorization to the actual first impact had medians 37, 38 and 22 ms. In every panel at least one authorization followed impact. The gap between host frame time and physical contact prevents inferring an equivalent hardware lead.

Do not infer that the ball itself changed horizontal direction by these amounts. Paddle movement, camera geometry, detector error, different activation rules and selection of historical recordings can all change the observed offset. The desk data come from earlier Reactive 8 play and include only logged activations. They do not measure present release safety, untriggered failures or sustained active hits. [CL1096](../cl1096_drifting_desk/README.md) tests a possible combination of changes.

Run `python -m scripts.continual.activation_view`. Python CPU 1.34 seconds.
