# Earlier elbow reversal on fast wings

A fresh-context review of successful and failed swings suggested comparing when the elbow leaves its tucked position. [TT1705](../tt1705_reversal_evidence/summary.json) reproduces the observation on seven historical rapid panels, including TT1605 and TT1652. Use the first public estimate to identify lateral flights with projected |x| above 20 cm at y = −1.53 m and incoming y velocity below −4.25 m/s. Among 56 such contacts, the mean paddle speed along the forward-facing surface normal was 1.115 m/s on the 21 legal returns and 0.727 m/s on the 35 losses. The shoulder and elbow accounted for 0.357 m/s of the 0.388 m/s difference using the fitted rotary map and the final full encoder interval before touch.

The difference persisted in 15 distinct pairs matched greedily on projected width, incoming pace, height and vertical speed. Mean shoulder plus elbow contribution was +0.253 m/s on wins and −0.046 m/s on losses. Across the 56 contacts, the lowest elbow reference in the preceding eight samples occurred 4.0 controls before the final full encoder sample on wins and 2.6 on losses. This retrospective comparison motivated the interventions. It cannot establish causality.

## Native practice

Predict the last full control by rounding the initial estimated flight time to y = −1.53 m in controls plus one. This clock was within one control on 52/56 contacts. Apply small elbow changes from control six onward and clip each rate to ±0.8. The primary advance moves some of the elbow action forward in time. The simpler release adds 0.16 to each command five through three controls before the estimate and 0.08 two controls before it. These isolated measurements use the original subsequent action sequence. They freeze the feedback that would normally respond to an altered swing.

| Signed command change | Earlier / 46 | Later / 30 | Saves | Losses |
|---|---:|---:|---:|---:|
| Incumbent | 15 | 12 | 0 | 0 |
| Advance | 15 | 15 | 4 | 1 |
| Reverse | 15 | 12 | 1 | 1 |
| Double advance | 14 | 14 | 2 | 1 |
| Elbow release | 18 | 15 | 7 | 1 |
| With shoulder | 18 | 15 | 7 | 1 |
| Opposite elbow and shoulder | 15 | 9 | 1 | 4 |
| Delayed advance | 16 | 13 | 2 | 0 |

The primary advance passed its diagnostic gate. The elbow release and its shoulder variant also improved both groups. Choose the simpler release for [new live games](../tt1703_live_elbow/README.md). Several source panels overlap the observation that motivated the test. The two columns separate historical periods only.

[Protocol](protocol.json) · [Results](summary.json) · [Command changes](../../scripts/experimental/tt1702_elbow_timing.py) · [Historical analysis](../../scripts/experimental/tt1705_reversal_evidence.py)
