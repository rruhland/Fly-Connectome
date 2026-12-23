# CL726 · Predicting the next encoder reading is easier than saving the next hit

[Protocol](PROTOCOL.md) · [Online controller](../../scripts/continual/motion_credit.cjs) · [Panel](../../scripts/continual/motion_credit.py) · [Verification](../../scripts/continual/motion_credit_score.py) · [Results](results.json)

**Reject this correction.** The online method reached nine consecutive active second and third hits in 16 offers vs five without preview. It won the exact same four as a 50 ms lead, a fixed response curve, exchanged shoulder and elbow curves, and ignoring pending motion. All four gains were on the moved camera (72604, 72608, 72610 and 72612). Aggregate improvement survives removing a seed and each body gains. There is no demonstrated dependence on learning these curves. Fifteen of 16 online trials ended at the edge and 72603 settled. No fourth hit was active. Only two ended near ready.

| Role | Pairs on lower / higher | Median third speed, mm/s | Active hits | Near ready | Reversals | Jerk/speed, s⁻² | Total late travel, ° |
|---|---|---:|---:|---:|---:|---:|---:|
| No preview | 0/11, 5/5 | −22 | 22 | 11 | 7 | 600 | 3.9 |
| Accurate preview | 0/11, 5/5 | 10 | 23 | 8 | 10.5 | 590 | 5.3 |
| Preview advanced 50 ms | 4/11, 5/5 | 101 | 27 | 7 | 13 | 696 | 5.4 |
| Online response | 4/11, 5/5 | 118 | 24 | 2 | 15 | 769 | 14.1 |
| Fixed response | 4/11, 5/5 | 99 | 27 | 1 | 15 | 722 | 12.5 |
| Exchanged curves | 4/11, 5/5 | 111 | 24 | 0 | 15.5 | 752 | 16.3 |
| Omit pending motion | 4/11, 5/5 | 119 | 24 | 2 | 15 | 780 | 14.0 |

Every condition had 15 active seconds, no active first hits and no early writes. The longest active sequence was three for the simple lead and two online. Median arm speed 11.9°/s without preview vs 12.6°/s online. Third radius medians 31.7 vs 31.2 mm. Median third rise increased from 36 to 56 mm, far short of the 160 mm goal.

## What the learner acquired

Each joint regresses changes in its measured angle on the past eight issued increments, including zeros. Before new labels, the impulse response has weights 0.25, 0.5 and 0.25 at reads two through four. Each update uses regularized least squares with prior weight 0.25. Given the confirmed or provisional deadline the same response gives a coefficient for the present increment and the estimated movement due to past increments. The local readout minimizes squared velocity error with costs 0.09 for departing from the direct table proposal and 0.04 for changing the last real increment. This is recomputed for both internal ticks. The physical reference is still limited on issue. Corrections start only after a provisional cue, with the original CL724 timing estimator updating throughout. Freezing refers to the additional response only.

An exploratory replay at the original no-preview inputs scored next-read movement on three pitch joints before each update, excluding completely empty command histories. Mean absolute encoder error per offer averaged 0.056° vs 0.105° frozen, 0.100° exchanged and 0.122° predicting zero. On the first five eligible reads it was 0.069° vs 0.082°, 0.082° and 0.116°. Prediction uses the quantized encoder, distinct from the true simulated angles used for motion scoring. This tests a simulated linear plant on its own clock. Fitting joint response leaves the blade motion, impact timing, later writes and drift unresolved.

Same supplied geometry and simulation limits as CL724. No hardware changes or table retention test. About 302.24 Python CPU seconds excluding Node.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.motion_credit "$k"
done
python -m scripts.continual.motion_credit_score
python -m pytest -q tests/test_motion_credit.py
```
