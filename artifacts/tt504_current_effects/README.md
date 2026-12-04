# TT504: cancel common-tail nominal teaching before collecting 180 queries

The scorer misclassified five of six real incumbent outcomes, including all
four actually paid shots. Do not fit winner-only or richer-label policies from
this calibration. The predeclared recognition gate fails, the 180-query course
is cancelled, and no extra ordinal or fresh-game probe was run. The native
incumbent remained exactly unchanged.

| Existing actual receipt | Paid by TT487 | Nominal baseline legal | Distinct clipped three-control prefixes | Attained-q clusters |
|---|---|---|---:|---:|
| 10151, first paid, tick 64 | Yes | No | 10 | 7 |
| 10151, second paid, tick 160 | Yes | No | 10 | 10 |
| 10151, terminal fault, tick 1198 | No | Yes | 11 | 10 |
| 6039, first paid, tick 66 | Yes | No | 10 | 0 |
| 6039, second paid, tick 144 | Yes | No | 11 | 11 |
| 6039, terminal fault, tick 590 | No | No | 11 | 8 |

The actual full points retain **12/12** and **6/6** legal/physically answered
returns respectively. Every issued command, event and native placement is
bitwise equal to the historical TT487 positive control. These are repeated
incumbent returns, not an acquired learner gain or independent new starts.

## What the nominal labels identify

Original teacher candidates are complete joint-reference schedules. Different
suffixes can explain score differences even when their initial commands are
identical. TT504 therefore does not treat the first command of the winning
teacher path as an identified good current action.

Instead, eleven interventions are zero, or +.20/−.20 normalized rate on one
of five joints for **three controls (50 simulated ms)**. The base TT487
controller still recomputes its normal command during that prefix. Each
intervention then follows the **same TT487 feedback rule**, on its own
predicted ball/body state. There is no separately selected command suffix.
This defines an option-value estimate under TT487 continuation, rather than
an instantaneous command score with unaccounted future actions. The proposed
deployment would select one current three-control motor bias and reevaluate;
it would not retrieve a stored path or run a near simulator.

All current query inputs are actual public camera ball fits, encoders and
issued references. During **training-only nominal forecasts**, subsequent
controller observations are p/v and attained encoders read from the isolated
teacher model. These are hypothetical perfect-tracking future observations,
not actual future RGB samples. The teacher's original native dynamics,
motor envelope, collision/clearance checks, forecast horizon and scalar
`tt38_joint_mpc.cost`/legal test are used without changing their physics.
No nominal success is counted as an earned reward.

The native forecast retains exact integration state after each control.
Python supplies the next command from the frozen TT487 controller and its
causal observation history. Every completed generated schedule is then run
again by the original unmodified kernel. On all **66** choices, rates, scalar
outcomes, feedback and precommand traces are bitwise identical between the
continued and original executions. Command-identical prefixes also receive
identical scores under the deterministic common suffix. This removes the
particular independent-suffix confound; it does not make the model's labels
physically correct.

## Motor authority and factual calibration

The choices have actual post-clipping diversity. Median first-command
diversity is ten, and median three-control prefix diversity is 10.5 of eleven.
The corresponding native rate counts agree; reference conversion differs
from the requested normalized rate by at most 1.12e−15. Median attained joint
state diversity is nine clusters at 1e−4 rad tolerance. The median largest
joint range across choices is .0519 rad. Five sites have a nominal cost
spread over .05, and two have both nominal legal and failed choices. One
6039 paid site faults in all eleven forecasts before the prefix ends, so
there is no valid three-control attained state to count there.

On the other five sites, the nominal baseline's measured three-control joint
attainment differs from the real baseline by .00062–.00896 rad on the worst
axis (median .00095 rad). Thus the prefixes can produce different motor
effects and the immediate baseline body prediction is often close. Neither
fact validates the later ball/control/landing outcome. This calibration does
not isolate which later model or observation-representation error causes the
five wrong factual labels.

The gate was fixed before collection: six completed sites; at least four
correct stock forecasts including a paid and a failed receipt; median at
least six distinct prefixes and attained states; median maximum joint range
at least .002 rad; and cost spread above .05 on at least three sites. All
authority checks pass, but factual recognition is **1/6**, with **0/4 paid**
and **1/2 failed** receipts recognized. More examples of these uncalibrated
labels would not satisfy the stated teaching experiment. This does not prove
that every relative ranking is wrong; that additional ordinal question was
explicitly left untested when the course was closed.

## Scope, costs and saved failure

Only the small six-site unactuated calibration ran, on one nice-12 core-1
worker. The preserved positive controls contain 1,909 actual controls and
955 stereo captures. The successful calibration process used **32.76 CPU /
37.19 wall seconds**, including **2.16 CPU seconds** for all six nominal
queries and their original-kernel parity rechecks. These timings exclude an
earlier failed receipt-writing attempt and are not the total study cost.

That first attempt completed the 10151 point and its three nominal queries,
then strict JSON rejected the expected NaNs in failed nominal outcome rows.
The failed log is preserved and already contains the same three contradictory
classifications. An encoding-only amendment writes those missing score cells
as null, records native prefix rates, and persists sites/native receipts
separately. The same original two-point calibration was repeated, without
changing inference, physics, actions, cues, scores or gate. Its 10151 labels
reproduce the failed log. The first attempt's raw trajectory and CPU/wall
timer were not preserved; it used at least 1,199 additional actual controls
and one completed point. Do not erase this cost or manufacture an exact
timing total. `failed-attempt.json` records the measurable lower bound and
the 1,255-control historical point length as a separate reference, not a
recovered measurement. Across both attempts, at least 3,108 actual controls
were used.

Both protocol versions, the failed log, all six site labels, native full
positive-control tapes, kernel parity, and factual encoder comparisons are
saved. No learned checkpoint, same-data winner/rich comparison or fresh
learner performance exists because the fixed calibration gate failed.

```sh
python -m scripts.experimental.tt504_calibration seal
python -m scripts.experimental.tt504_calibration run
python -m scripts.experimental.tt504_report
```

Use the pinned project Python with `PYTHONPATH=.:src`, EGL and one-thread
BLAS/OpenMP. The native process sets its own core and low priority. Existing
protocol hashes reject source changes; do not rerun native work simply to
regenerate the report.
