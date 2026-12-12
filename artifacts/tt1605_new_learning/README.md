# Learning from faults displaced a win on new rapid games

**Keep the incumbent.** Each condition played twelve complete preassigned TT1366 starts with independently carried TT994 memory. All returned their first opportunities. The new online rule did better than the same rule without paired practice. Frozen and ordinary each scored two more than online. No rule reached the broad milestone.

| Player | Median | Returns | Physical replies | Multiple changes | Consecutive multiple | Opposite wings | Native commands |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 1.5 | 23 | 23/23 | 7/15 | 3/6 | 2/7 | 3,810 |
| Frozen values | 1.5 | 23 | 23/23 | 7/15 | 3/6 | 2/7 | 3,805 |
| Online values | 1 | 21 | 21/21 | 5/13 | 2/4 | 1/5 | 3,668 |
| Cold values | 1 | 16 | 16/16 | 2/10 | 0/2 | 0/4 | 2,954 |

The [TT1603 controller](../tt1603_live_credit/README.md) and [TT1602 learning rule](../tt1602_transfer_values/README.md) stayed fixed. All four players share the action interface and learn ordinary TT994 skills. Cold starts with no paired value examples but has the same movement library. Frozen and online begin with the same 97 examples. Each actual public award updates the new readout only in online and cold. The incumbent always keeps its ordinary movements. Serves do not count, opponent misses preserve returns, and only actual arm failures end each game. This was a small developmental comparison after a historical save.

## Why the same program hurt here

On launch 4987, the online and frozen players had identical histories up through the +6 decision within that point. Online chose program 17 and sent the ball wide. Frozen kept the ordinary finish and earned that return plus the next one. Two earlier losses on 15100 and 12324 jointly reduced the estimated value of the ordinary finish from 0.349 to 0.232 after including the two earlier wins. The estimate of program 17 also fell, from 0.383 to 0.369. That was enough for the difference to exceed the switch threshold of 0.1. Suppressing either loss update separately would have kept the original choice without changing earlier actions. The [trace](../tt1606_reward_trace/summary.json) holds the observed history fixed for this analysis. Only the frozen and online outcomes were played live.

On [the historical save](../tt1604_credit_audit/historical.json) program 17 brought a left shot back. On 4987 it lost a right shot. The only two program 17 recoveries among the 97 training examples were on the left, 10576 and 15284. The public features reflect the two wings together. Different contact heights, angles and timing also distinguish these cases. The evidence does not isolate which difference matters.

## Actual rapid variety

In the online condition the middle 80% of measured follow-ups spanned −32 to +30 cm laterally, 85–103 cm high, 2.76–4.49 m/s forward speed, −13.3° to +10.8° in angle and 48–94 cm bounce depth. The middle 80% of far contact intervals was 1.45–1.86 seconds. There were 14 special brush and seven ordinary deliveries, one second-choice target, and no comparable transition below all five [TT1185 thresholds](../../scripts/experimental/tt1185_switch_audit.py). Three transitions lacked a line comparison, one returned. Large lateral, height, pace, angle and depth changes respectively earned 5/12, 2/7, 4/5, 4/10 and 2/9. These samples cannot establish 99% population reliability. The analysis of [coverage across five earlier panels](../tt1640_signed_partner/README.md) gives the reach limitations.

[Native audit and full scores](../tt1604_credit_audit/new.json) · [Protocol](online/protocol.json) · [Runner](../../scripts/experimental/tt1605_new_learning.py) · [Tests](../../tests/test_tt1600_live_credit.py)

Run from the repository root in a copy with the enrolled protocols and banks, before generated role files, summaries and replay. Preserve enrollment and mode names. Reruns change timing fields and dependent hashes.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
m=scripts.experimental.tt1605_new_learning
for mode in online frozen prior cold
do
    .venv/bin/python -m "$m" play "$mode" 0
    .venv/bin/python -m "$m" witness "$mode"
done
.venv/bin/python -m scripts.experimental.tt1604_credit_audit new
.venv/bin/python -m scripts.experimental.tt1606_reward_trace
```
