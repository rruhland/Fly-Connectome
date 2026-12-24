# CL848 · Average motion prediction improved while shoulder reversals became less likely in the forecast

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/hold_risk.py) · [Results](results.json) · [Tests](../../tests/test_hold_risk.py) · [Public Desk 65 recordings](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65)

**Do not use this predictor to declare the arm settled.** Keeping experience from preceding activations reduced classification loss on unchanged targets from .2681 to .1986. Adding table experience lowered this to .1942 but all three donors worsened the reversal score. These eight R8 activations were previously studied. No new motion, independent hardware validation or action selection.

## Measured pitch motion

Predict the next increment as negative, quiet or positive. Material means at least two counts, about .176°. Held means all three pitch targets stayed the same as at the preceding selection. This permits repeated writes. Each completed interval gives three joint predictions. R8 has 197 such intervals including 72 holds.

| Prior and updates | Held Brier by activation | Without 56 | Changed | First five | Final write onward | Material | Reversal |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clear each activation | .2681 | .2588 | .485 | .560 | .250 | .955 | 1.255 |
| R8 alone, continuing | .1986 | .1866 | .409 | .337 | .225 | .889 | 1.456 |
| Table + R8 | .1942 | .1816 | .390 | .276 | .225 | .810 | 1.539 |
| Simulated desk + R8 | .2037 | .1920 | .399 | .287 | .225 | .869 | 1.540 |
| R7 + R8 | .1956 | .1837 | .389 | .287 | .225 | .837 | 1.487 |

Sum squared probability errors over three outcomes, lower is better. The two held columns weight activations equally. Other columns pool eligible joint readings. Removing 56 also removes its updates. Of 216 held joint readings 34 moved materially. The pooled binary losses for movement were .1113, .0921, .0909, .0937 and .0915 in row order. None gave ≥90% probability to quiet on a held material movement. On changed targets these counts were 0, 5, 6, 6 and 4.

Held loss for a fixed quiet or constant-velocity guess was .4009 or .3384. Frozen table, simulated desk and R7 histories scored .2220, .2424 and .2248. Updating with their source labels reversed gave .2285, .2283 and .2260. No valid donor lowered loss 10% against continuing R8 alone. Only table survived removing the most favorable activation.

## What the averages miss

All six successive opposite material changes were negative to positive **at the shoulder**. The table gives the probability assigned to the correct sign before its receipt. Intervals are zero-indexed. This definition excludes reversals separated by smaller movements.

| Activation / interval | Held | Reset | R8 alone | Table + R8 | Simulated desk + R8 | R7 + R8 |
|---|---|---:|---:|---:|---:|---:|
| 51 / 8 | yes | .094 | .094 | .036 | .039 | .054 |
| 52 / 8 | yes | .076 | .047 | .036 | .036 | .040 |
| 53 / 23 | no | .174 | .163 | .154 | .158 | .173 |
| 56 / 7 | no | .087 | .023 | .021 | .021 | .023 |
| 56 / 23 | yes | .193 | .067 | .065 | .065 | .068 |
| 57 / 16 | no | .155 | .158 | .149 | .152 | .160 |

On 51 the shoulder reached the requested count as it moved −4, then moved +2. On 52 it was still three counts short and reversed anyway. Keep both as diagnostics. Check whether pooling axes and mirroring movements lost a useful distinction. Six events cannot establish the mechanism or a physical frequency. The short histories end near the final writes and cannot validate a half-second recovery.

## Estimator

Match current and two past issued changes, previous target minus current reading and two earlier measured increments. Normalize by maximum command increment at each native rate. The material threshold of one quarter of that increment gives a different physical threshold on table. Pool pitch axes and mirror each example at half weight per direction. Use Gaussian similarity of width .5, cap the total donor mass at four and add earlier R8 observations and a one-count (.2, .6, .2) prior. A time mask withholds all three current outcomes and every future observation during retrieval. Frozen uses only the source and prior. Trajectories stay fixed.

The separate donors are 8,383 intervals from 24 [CL651](../cl651_fresh_motion/README.md) table games, 1,872 from 18 [CL834](../cl834_crossed_desk/README.md) visual preparations and releases, or 198 from R7 activations 41–50. Unequal histories, time spent at rest and different clocks limit comparison. With the pinned public Git object available locally, run `python -m scripts.continual.hold_risk` and `python -m pytest -q tests/test_hold_risk.py`. About 1.00 Python CPU second excluding tests.
