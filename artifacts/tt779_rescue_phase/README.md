# Does a recoverable shot need the whole movement?

Use the 14 ordinary movements in [TT778](../tt778_short_teacher/README.md), including the one coach failure. All 14 were real arm faults. The previous experiment identified a difference in the teachers' early movement. Here we measure the effect of supplying the first or last part of their actual movement, using TT670 rehearsal from the public cue. TT754 still recomputes the ordinary finish using the posture obtained in rehearsal. Teacher drive targets use the issued rates plus encoder feedback at the teacher's observed state, truncated to 20 controls. A blend is applied to the feedback drives before converting to bounded rates.

| Supplied movement | Legal / 14 | Gain | Loss |
|---|---:|---:|---:|
| Original | 3 | 0 | 0 |
| First five teacher commands | 6 | 3 | 0 |
| First ten | 8 | 6 | 1 |
| Final ten | 8 | 5 | 0 |
| Both halves | 13 | 10 | 0 |
| Both in 40 cosine coefficients | 12 | 9 | 0 |
| Half the difference, both phases | 12 | 9 | 0 |
| Quarter difference | 7 | 4 | 0 |
| Mean difference on other successful lessons | 8 | 5 | 0 |

Both halves together helped most. Partial teacher changes can work even though the plate position and orientation differed considerably between the learner and teacher. Supplying the actual movement uses hindsight. The final row excludes the test game but can use subsequent rescues and has no control for the successes at risk. [TT780](../tt780_onset_transfer/README.md) includes earlier successful strokes in evaluation.

The original simulation graded three actual failures as wins. It cannot establish a real recovery. The camera stream is recorded even when the body changes. No new teacher queries or native play. Preparing the comparison took 0.85 CPU seconds and rehearsal 4.80.

[Protocol](protocol.json) · [Individual grades](summary.json) · [Implementation](../../scripts/experimental/tt779_rescue_phase.py). Run `python -m scripts.experimental.tt779_rescue_phase run`.
