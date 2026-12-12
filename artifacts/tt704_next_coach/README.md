# Coach the difficult return itself

**The teacher rescued 19 of 22 missed returns and preserved 14 of 15 successful controls.** All 20 changes passed independent signed replay with native physics, identical events and placements, and CAD clearance checks over 8,008 controls. This is a training intervention on historical starts.

| TT582 next shot | Cases | Coach previous stroke, then TT553 | Keep previous stroke, coach this one |
|---|---:|---:|---:|
| TT553 failures | 22 | 19 | 19 |
| First paid draw per affected game | 15 | 13 | 14 |

The two interventions each recovered two failures the other missed. By hindsight at least one worked in 21 of 22. Coaching the preceding stroke changes the incoming ball, while coaching the current one faces the exact original arrival. The latter reproduced the original camera estimate, encoders, integrated reference, pupil proposal, previous commands and physical arrival fingerprint before intervention. The former is a subset of [TT703](../tt703_teacher_setup/README.md), where the full roster also included games with four successful replies. Only the current intervention has identical incoming flights to the 22 historical misses. The comparison does not measure which option an online policy could select in advance.

The TT476 planner controls up to 20 ticks after the visible cue and hands back to TT553. Every one of the four remaining faults had a table bounce at least five ticks after the cue. [TT705](../tt705_late_bounce/README.md) checks the size of this group. Coaching took 313.8 CPU seconds and replay 156.4. This passed the training-source gate. The next question is how much of that effect a direct learner can keep.

[Protocol](protocol.json) · [Results](summary.json) · [Signed audit](signed.json) · [Experiment](../../scripts/experimental/tt704_next_coach.py) · [Analysis](../../scripts/experimental/tt704_report.py)

The trial's actual_suffix begins at the TT582 first cut for replay. Its public_suffix begins at second_cut, the later teaching window.

```bash
m=scripts.experimental.tt704_next_coach
python -m "$m" design
for i in 0 1 2 3; do python -m "$m" "$i" & done
wait
m=scripts.experimental.tt704_report
python -m "$m" report
for i in 0 1 2 3; do python -m "$m" "$i" & done
wait
python -m "$m" signed
```
