# CL724 · A better forecast didn't make the third strike more reliable

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/rebound_preview.cjs) · [Trials](../../scripts/continual/rebound_preview.py) · [Verification](../../scripts/continual/rebound_preview_score.py) · [Results](results.json)

**The one-step forecast arrived 222.5 ms before the third hit, vs 110 ms for renewed optical confirmation on the original path.** Median absolute error was 6.9 ms. Using it made the arm move differently before every third hit, yet the same four of 12 offers got consecutive active seconds and thirds. With the full forecast, two of nine lower flights and two of three higher ones succeeded. The 100 mm split by the baseline second rise is descriptive.

| Provisional cue | Median absolute error, ms | Pairs | Active hits | Longest active run | Near ready | Reversals | Jerk per speed, s⁻² |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shadow only | 6.9 | 4 | 16 | 2 | 9 | 7 | 577 |
| Measured rebound and motion | 6.9 | 4 | 19 | 4 | 7 | 11.5 | 536 |
| Fixed rebound 0.8 | 24.7 | 3 | 18 | 4 | 7 | 11 | 536 |
| Reflect estimated rebound about 0.8 | 48.1 | 3 | 18 | 4 | 7 | 11.5 | 530 |
| Assume stationary surface in preview | 45.1 | 6 | 21 | 3 | 2 | 15 | 682 |

All first hits passive, all seconds active, no early commands. Median permission, first write and measured movement above 0.17° came at 150, 250 and 467 ms from release. Both gains from assuming a stationary paddle were with the standard pitch response and moved cameras. Upward speed at the third hit increased on all twelve vs the measured forecast. That ablation also increased median whole-arm speed from 12.2 to 14.0°/s and total late travel from 3.40 to 9.59° vs no preview. Movement quality and recovery do not support promotion.

## How to reproduce the evidence

Use the existing CL721 permission, CL719 public goal, 30 Hz encoders and three observations for confirmed flight changes. The first new approach yields an effective relative speed ratio from an earlier approach, encoder speed and the newly estimated returning speed. Bracket the next predicted encounter with encoder readings. Combine the estimated ratio, incoming and encoder velocities to predict one further flight, using the table acceleration. This cue can fill a gap after a confirmed request expires. Only observed flights train the estimator. The motor keeps estimating per-joint timing in all conditions. The forecast supplies zero lateral speed until camera confirmation. There is no bounce rehearsal or carry between offers.

Each condition sees its own newly rendered images after divergence. Arrival errors use the first provisional cue and the **same unmodified third hit**. The scorer checks common observations and movement before intervention, all motor decisions, eligibility and simulated contacts. Arm speed comes from the simulated measured angles. Near ready requires the last five samples within 0.35° of ready on all axes. As in CL722, fixed ready geometry, known size, image scale inferred from the held ball and a nominal frame age remain assumptions. The desk has no measured depth motion input, no physical safety evidence and no native table evaluation. Independent reviews by method_challenge and rebound_audit. CL725 separates earlier scheduling from higher requested speed.

Use the CL711 environment and Node. About 211.18 Python CPU seconds excluding Node.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.rebound_preview "$k"
done
python -m scripts.continual.rebound_preview_score
python -m pytest -q tests/test_rebound_preview.py
```
