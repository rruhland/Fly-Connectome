# Desk 24 · What happens when lift targets outrun the joints?

Ready now reports a sustained target change with flat joint feedback
after a stroke. Both experimental motor corrections stay offline.
All new trials used a fake Sandbox bus. No device was opened.

## What the arm reported previously

In the third of four saved physical attempts, the elbow target moved
as far as 7.03° from the initial reference. Its encoder span was zero.
The wrist flex target changed by up to 4.84° with a 2.29° measured
span including the last read. None of this identifies the mechanical
cause. The original logs predate the current desk controller.

[Motion report](../../../scripts/continual/bounce_motion.py) now
measures elapsed time under a change of at least 1.75° from the
initial command, in one direction with consecutive 16–55 ms reads.
A reversal or a small target resets that interval. A final read
can close an interval. A final write alone adds no time. Report
the longest duration at or above 150 ms if the entire active encoder
span is below the existing 0.25° response threshold. Only the elbow in
that third log qualified, at 301 ms. The UI reports **flat 301 ms** in
the elbow response slot and logs `flat_feedback_ms`. No change to
learning, arming, motor settings, hold, return or stopping behavior.

An initial 0.13° criterion missed two-count jitter. On 432 development
draws it flagged six of 180 pitch axes with zero upward speed and a
large enough request. On 480 fresh draws in reverse drive order the
0.25° rule gave the following counts. The table counts individual
pitch axes in activated attempts with a peak absolute target change
of at least 1.75°.

| Input | Zero lift speed | Flagged | Positive lift capacity | Flagged |
|---|---:|---:|---:|---:|
| Numeric marks | 99 | 52 | 387 | 0 |
| Rendered table | 101 | 53 | 367 | 0 |

The binary comparison uses the evaluator's upward speed ceiling.
Some zero-speed axes can lower. A short request, noise, or any
substantial movement elsewhere in the attempt can hide a problem.
No flag does not prove normal motion. A flat trace can also come
from stale feedback. This is a display cue only.

## Can the learner preserve room for the next stroke?

The [experiment](../../../scripts/bouncing/headroom_score.py) starts
from [Desk 22](../desk22/README.md) with independent online state per
role. Recorded host timing, paired optics, drive changes, asymmetric
load, clipped lift travel, grip perturbations and return scoring use
the same harness. Placement is held fixed across roles without a
simulated operator correction. Rendered tests use synthetic room
scenes, shutter integration on the table and blurred wrist marks.

A repeat requires two contacts with active control, upward surface
speed above 10 mm/s and at least 45 mm rise each, followed by a
settled return within 1.5° of home. Triples count three such
contacts before the return check. Early counts use the first two
draws of every drive group, including the initial group.

**Restricting new lift.** [Headroom](../../../scripts/continual/bounce_headroom.py)
compares measured pitch travel from the loaded starting pose to
the last acknowledged target change. Reduce additional upward
increments if the gap exceeds expected slack plus travel over the
estimated delay and one command period. The retained bank uses
encoder evidence only. In 120 numeric draws this scored 53 repeats
with recovery vs 54 unchanged, 55 with the speed ordering reversed
and 60 with a flat 1° allowance. In 144 new numeric draws the 1°
allowance fell to 64 vs 68 unchanged. Reducing it to 0.7° scored 47
despite lowering median second tilt from 3.11° to 2.18°. A learned
slack allowance plus 0.62° scored 65. In 75 rendered 30 FPS draws
both 1° and the learned allowance scored 45 vs 41. There was no
consistent benefit to limiting lift throughout the attempt.

**Releasing outstanding lift.** On the first table player update
after an optical rise, reduce any excess target over measured lift
for two exchanges. Limit the extra reduction to 1.75° per axis per
exchange and never take the correction beyond the starting target.
Keep larger returns already requested by the motor. The learned
variant also credits forecast travel over the next 100 ms. The
partial variant gives back 40% of the outstanding target relative
to home. In 144 development draws the measured rule scored 67 vs
62 unchanged. Retaining 1° per axis for two reads scored 66,
but applying that rule for four reads scored 47.

| Fresh numeric, 192 | First up | Returned | Repeat and return | Early | Triples | All assisted contacts |
|---|---:|---:|---:|---:|---:|---:|
| Ready | 119 | 179 | 71 | 12 | 8 | 232 |
| Measured | 117 | 180 | 74 | 14 | 9 | 222 |
| Forecast | 117 | 180 | 73 | 14 | 10 | 223 |
| Partial | 118 | 181 | 72 | 13 | 10 | 222 |
| Frozen inverse with measured rule | 117 | 180 | 70 | 16 | 11 | 216 |
| Fresh table inverse and timing history per drop | 117 | 180 | 71 | 16 | 9 | 215 |
| Cold inverse with measured rule | 1 | 181 | 0 | 0 | 0 | 2 |
| CL694 reset without desk shaping | 17 | 132 | 3 | 1 | 2 | 29 |
| Passive | 0 | 180 | 0 | 0 | 0 | 0 |

| Fresh rendered, 144 | First up | Returned | Repeat and return | Early | Triples | All assisted contacts |
|---|---:|---:|---:|---:|---:|---:|
| Ready | 102 | 136 | 53 | 14 | 4 | 182 |
| Measured | 102 | 136 | 46 | 13 | 4 | 169 |
| Forecast | 102 | 136 | 45 | 13 | 5 | 170 |
| Partial | 102 | 136 | 47 | 13 | 4 | 171 |
| Frozen inverse with measured rule | 101 | 136 | 39 | 12 | 4 | 162 |

Numeric activation was 183/192 and rendered activation 140/144.
Against Ready the measured rule gained nine and lost six numeric
repeats, tying after removing its best group. It gained two and
lost nine rendered repeats. On changed drives and grips the same
comparisons were 37 vs 35 numeric and 20 vs 23 rendered. Against
the frozen inverse with the same correction the updating learner
gained nine and lost five numeric, gained seven and lost zero rendered.
The net gains excluding the best group were one and five. These
within-rule gains do not support replacing Ready.

The correction is conditional on an observed rise, but later attempts
can differ before contact through carried motor and timing history.
Of seven rendered losses with the first differing command at or after
the original first contact and a second contact available, the median
lead to the original second contact was only 100 ms. In a separate
test we acted on the first visible rise directly, allowing corrections
only in the first 190 ms after activation. Repeats reached 60 vs 58
on 120 numeric drops and 45 vs 44 on 120 rendered drops. Rendered
gains vanished without the best group, and numeric triples fell from
ten to seven. There is little evidence to spend two control cycles
on this correction. The next problem is to preserve upward velocity
during the strike while keeping the next landing on the blade.

## Reproduction

Use the project environment with single-threaded BLAS. Run both
regular and transfer panels for each row. For transfer add 100 to
the seed and append `--transfer`. Each six-panel range uses the
first seed for numeric, plus 200 for 20 FPS and plus 400 for 30 FPS.
Pass the resulting files from the same study to the
[audit](../../../scripts/bouncing/headroom_audit.py). Recorded
camera clocks and private drop logs stay local.

| Study | First | Count per drive | Options |
|---|---:|---:|---|
| pilot | 133000 | 5 | |
| slack | 133200 | 6 | --reverse |
| slack | 133400 | 5 | --fps 30 |
| rise | 133600 | 6 | |
| check | 134000 | 8 | --reverse --synthetic |
| render | 134200 | 6 | --reverse --fps 20 |
| render | 134400 | 6 | --reverse --fps 30 |
| early | 134600 | 5 | six panels |
| feedback | 135200 | 9 | six development panels, original cutoff 0.13° |
| feedback | 135800 | 10 | six fresh panels, --reverse |

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m pytest -q tests/test_bounce_headroom.py tests/test_bounce_motion.py
python -m scripts.bouncing.headroom_score check --first 134000 --count 8 --reverse --synthetic --out runs/desk/headroom134000.json
python -m scripts.bouncing.headroom_score check --first 134100 --count 8 --reverse --synthetic --transfer --out runs/desk/headroom134100.json
python -m scripts.bouncing.headroom_audit runs/desk/headroom134000.json runs/desk/headroom134100.json
python -m scripts.bouncing.headroom_audit runs/ready/drops
```

In check and render, `relative` is the measured rule. In rise,
`pending` is the measured rule and `relative` retains 1° per axis.
Feedback runs use only the unchanged Ready motor. To reconstruct
the original cutoff on simulated logs, exclude flat results with
a recorded encoder span above 0.13°.
