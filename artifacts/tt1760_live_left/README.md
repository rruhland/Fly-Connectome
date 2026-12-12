# Fast left-wing proposals in complete rapid games

On the full TT1703 deck, the combined TT1720 and TT1721 opponent answered every earned shot and reproduced all 12 ordinary game scores and physical histories. Both earned left-wing searches retained the incumbent stroke. Therefore this panel supplies a fallback and reliability check, with zero additional signed opportunities. All 4,632 controls in the changed run reproduced under independent native replay. [TT1703 comparison](1703/summary.json) · [Signed command witness](1703/replay/prior.json)

| Full TT1703 panel | Ordinary | Combined search |
|---|---:|---:|
| Median complete streak | 2.5 | 2.5 |
| Whole-panel arm awards and physical replies | 31/31 | 31/31 |
| Earned left requests using the combined search | 0 | 2 |
| Searches retaining the original stroke | — | 2/2 |
| Timed-or-touched left opportunities, legal returns | 1/2 | 1/2 |
| Timed-or-touched right opportunities, legal returns | 2/2 | 2/2 |
| Optical fast left-wing returns | 0/2 | 0/2 |
| Optical fast right-wing returns | 2/7 | 2/7 |
| Receive-line multiple changes, legal returns | 15/25 | 15/25 |
| Receive-line consecutive multiple changes, legal returns | 6/12 | 6/12 |
| Receive-line opposite wings, legal returns | 3/8 | 3/8 |
| All-bounce multiple changes, legal returns | 11/20 | 11/20 |
| All-bounce consecutive multiple changes, legal returns | 2/6 | 2/6 |

Both runs used the same preassigned opening deck and TT994 starting memory. The near motor and optical policy ran online and kept its own ordinary reward updates across games. Every game continued through the first arm fault. The combined opponent uses the original nominal request and seeded brush direction. For a left request it first tries the TT1720 proposal guides, then tries TT1721’s distinct-bounce-depth shortlist if the first search keeps the original. It requires a signed left patch, both multi-change forecasts, and the prior pace and cadence tolerances. The selected paddle stroke still needs actual powered contact and a legal bounce. The original TT1366 plan remains the fallback. [Live runner](../../scripts/experimental/tt1760_live_left.py) · [Receive audit](../../scripts/experimental/tt1761_live_left_audit.py)

The signed receiving audit reconstructs uninterrupted post-bounce paths from the recorded native table separations. It reports crossings of timed stock blade patches and actual native contacts before applying the left and right thresholds at ±0.40 m. Optical fast-wing counts use the existing controller-facing onset rule, with its own pace and lateral projection thresholds. The fixed-line multiple-change audit requires both consecutive receive-line records. The all-bounce audit keeps deliveries that bounced beyond the receive line. [TT1640 reach method](../tt1640_signed_partner/README.md) · [TT1544 all-bounce audit](../tt1544_bounce_pressure/README.md)

## Full-game development comparison on TT1507

All 12 TT1507 starts were played in enrollment order. This panel includes the three original pilot successes. The combined opponent answered all 23 earned shots and kept the median at 2. It produced three actual timed left crossings where the ordinary games had zero. The arm touched all three and returned one. On 3584 it lost the changed reply and the streak fell from 3 to 1. On 10825 both versions lost the reply and the streak stayed at 2. On 7204 both returned it and the streak stayed at 2. Those three were the only games with changed physical event histories. All 3,744 controls in the changed run independently reproduced. [TT1507 audit](1507/summary.json) · [TT1507 signed command witness](1507/replay/prior.json)

| Full TT1507 panel | Ordinary | Combined search |
|---|---:|---:|
| Physical replies to earned shots | 25/25 | 23/23 |
| Earned left requests searched and selected | — | 3/3 |
| Timed left crossings | 0 | 3 |
| Timed-or-touched left opportunities, legal returns | 0/2 | 1/3 |
| Timed-or-touched right opportunities, legal returns | 2/2 | 1/1 |
| Optical fast left-wing returns | 2/3 | 2/3 |
| Optical fast right-wing returns | 1/4 | 1/4 |
| Receive-line multiple changes, legal returns | 10/19 | 8/17 |
| Receive-line consecutive multiple changes, legal returns | 4/9 | 3/7 |
| Receive-line opposite wings, legal returns | 6/11 | 5/9 |
| All-bounce multiple changes, legal returns | 8/18 | 6/16 |
| All-bounce consecutive multiple changes, legal returns | 1/7 | 0/5 |

All three changed shots matched the prior physical request, the issued controls through the preceding award, and both measures of multiple changes. Their realized forward paces increased by 0.404, 0.004 and 0.202 m/s on 10825, 3584 and 7204 respectively. The far-strike interval on 10825 increased by 69 ms and was unchanged on the other two. Carried learner memory differed at the start of 3584 and 7204. A shorter later sequence on 3584 changed the denominator for whole-panel diversity. Keep TT1366 as the ordinary rapid opponent pending broader coverage on independent starts. [TT1507 matched visits](1507/summary.json) · [TT1720 pilot](../tt1720_fast_left/README.md) · [TT1721 pilot](../tt1721_depth_priority/README.md)

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1760_live_left design 1703
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1760_live_left run 1703 2
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1760_live_left witness 1703
taskset -c 2 .venv/bin/python -m scripts.experimental.tt1761_live_left_audit 1703
```

Use panel `1507` in the same four commands to reproduce the development comparison.

```sh
taskset -c 2 .venv/bin/python -m pytest -q tests/test_tt1760_live_left.py
```
