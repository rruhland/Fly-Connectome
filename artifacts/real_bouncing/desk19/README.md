# Desk 19 · Schedule the feedback read around the table camera

Ready now [schedules idle reads](../../../scripts/bouncing/ready.py)
when recent local frames are predictable. Across 192 rendered drops
on recorded camera clocks, mean activation advanced by 5.9 ms and
four more trials achieved repeated lifts with recovery. The benefit
was concentrated in the 30 FPS group. All work was offline. Physical
timing and repeated real bounces remain unverified.

## What changed

The [Desk 18](../desk18/README.md) processing speedup made a frame
available earlier. A fixed 30 Hz control loop can still miss it by
a fraction of a cycle. Across four physical logs, 201 idle joint reads
took 9.38–11.56 ms with a median of 10.74 ms. Ready snapshots the
processed camera buffers immediately after this read.

[Arrival](../../../scripts/continual/bounce_arrival.py) predicts the
next completion using medians of recent frame periods and processing
durations. It aims to sample six milliseconds later. A read taking
about as long as the previous one should finish near this target.
Long gaps are divided and planned intervals stay within 22–42 ms.
The estimator needs five to nine local completed frames. At least
two thirds of the gaps must be within 1.5 ms of the median. Stale,
remote or irregular history falls back to the normal schedule.
A read taking over 14 ms also uses the normal schedule.

Only a **held exchange without any write** can reschedule the next
read. Ready still requires manual arming and its existing steady hold
and optical descent. The scheduler cannot propose a joint target.
After activation the original 30 Hz cadence applies, including return.
The learner still receives direct encoder feedback and acknowledged
joint targets. No changes to motor output limits, camera exposure,
learned coefficients, input privileges or checkpoint format.

Exchange logs record planned `idle_interval_ms` when adjusted.
The summary counts scheduled reads and reports the newest table
frame's age and time since processing at activation. Actual shutter
time and sensor delay remain unknown. Logs still replay from recorded
samples. All four historical physical logs replayed with 186 verified
marks. The virtual Ready test covers two drops, an updated checkpoint,
home return and replay at a simulated 48 ms camera period.

## Evidence

The [experiment](../../../scripts/bouncing/arrival_score.py) randomizes
the initial readback over ten 300 Hz integration ticks independently
of the world and table clock draws. This removes the fixed release
phase in Desk 18. Matched policies get the same phase. All use the
faster mask budget. We round the simulated idle interval to the nearest
physics tick. Noise is sampled on the original 30 Hz grid, so two idle
reads in a single period share the same simulated encoder error. The
fake bus has instantaneous readout. The separate observation replay
below uses physical read durations.

An upward hit requires vertical blade speed above 10 mm/s. Assisted
hits must also occur during active control and produce at least 45 mm
of rise. Repeat with recovery requires two such hits and settling
within 1.5° of home. Delay and frame age are means among activations.
The simulator alone knows the release instant, impact and drive lag.

### Final schedule on fresh trials

| 192 rendered attempts, recorded clocks | Fixed | Scheduled | Frozen CL694 scheduled |
|---|---:|---:|---:|
| Blade acquired | 184 | 184 | 184 |
| Activated | 161 | 161 | 161 |
| Mean release delay, ms | 132.2 | 126.3 | 126.3 |
| Mean latest frame age, ms | 20.9 | 12.7 | 12.7 |
| Up at first hit | 108 | 115 | 110 |
| Late for simulated drive queue | 39 | 29 | 29 |
| Three assisted hits | 4 | 10 | 10 |
| Ended at edge | 138 | 144 | 143 |
| Settled at home | 156 | 156 | 156 |
| Repeat with recovery | 44 | 48 | 45 |
| First two after drive changes | 12 | 11 | 9 |

No early starts. The scheduler gained 13 repeats and displaced nine.
Average idle reads rose from 22.1 to 24.7 per attempt. The unfiltered
schedule activated at the same times and had identical repeat outcomes.
At 20 FPS both schedules achieved six repeats in 72 trials. At 30 FPS
the count rose from 38 to 42 in 120 trials. Frame rates use different
drives, lighting and grip profiles. Their difference cannot isolate
frame rate alone. The first pair of panels tied at 24/88. The
reversed-order panels improved from 20 to 24/104.

| 192 numeric attempts, recorded clocks | Up first | Settled | Repeats | Regular / transfer repeats |
|---|---:|---:|---:|---:|
| Fixed idle schedule | 119 | 185 | 72 | 30 / 42 |
| Scheduled | 136 | 185 | 80 | 35 / 45 |
| Frozen motor | 133 | 185 | 79 | 36 / 43 |
| Restart motor learning each drop | 133 | 185 | 79 | 36 / 43 |
| Rotate action labels across joints | 136 | 185 | 79 | 35 / 44 |
| Cold motor | 4 | 185 | 1 | 1 / 0 |
| CL694 reset | 17 | 138 | 5 | 2 / 3 |
| Passive | 0 | 182 | 0 | 0 / 0 |

All activated 189 times. Mean delay fell from 124.3 to 114.5 ms,
with 24 repeats gained and 16 lost against fixed timing. Repeats in
the first two drops after drive switches fell from 16 to 13. There
were nine more edge exits. Against matched frozen, scheduled online
learning gained eight and lost seven. Restarting the learner each
drop changed issued targets in 67 attempts, all after first impact,
consistent with [CL694](../../cl694_encounter_repeat/README.md).
The carried motor diverged in 166 attempts, 100 before first impact.
The rotated action control finished one repeat behind. This weak
separation limits the evidence for learning the correct joint
association. The acquired motor remains essential here.

### Timing robustness and development

* Before the regularity check, the pilot improved first lifts from 110
  to 122 on 168 numeric attempts and repeats from 63 to 65. On 65
  rendered attempts repeats rose from 13 to 16. Simply reading every
  24 ms scored ten. On 240 more numeric attempts repeats rose from
  98 to 103 and on 216 rendered attempts from 51 to 56.
* Irregular synthetic clocks add independent 3 ms Gaussian jitter
  clipped at 7 ms and discard 3.5% of exposures at random. Without
  checking regularity, repeats fell from 29 to 27 on 77 rendered
  attempts. With the check on 104 new irregular attempts, both fixed
  and scheduled produced 69 upward first hits. Scheduled gained one
  repeat and lost three (35 vs 37). Unfiltered gained seven and lost
  nine. The check reduced disruption but did not eliminate the loss.
* [Observation replay](../../../scripts/bouncing/arrival_replay.py)
  varied read durations using the 201 saved exchanges and modeled
  image processing separately. Across 32 timing draws per selected
  window, both schedules recognized the same two of six drop-like
  windows. Mean offsets from the selected table frames went from
  73 to 60 and 66 to 59 ms. Both stayed idle on the three carried
  controls. Actual release times are unknown.
* In 300 synthetic falls both activated 295 times without premature
  starts. Mean delay went from 121.5 to 117.6 ms. Across 300 trials
  each of seven negative controls there were two false activations
  from slow lowering at fixed cadence and zero with scheduling.
  Feedback gaps spanned 20.1 to 43.3 ms with scheduling. These draws
  cannot rule out false cues in other scenes.

The unresolved 20 FPS misses, edge exits and weak action-label
control remain important. The wrist stream still uses projected
marks averaged over a shutter. The rendered table camera uses one
room background and does not model fingers, changing camera mounts
or an entire physical arm.

## Reproduction

Use the project environment and sibling Sandbox fake. The synthetic
example works without private capture files. For local recorded runs
omit `--synthetic` and supply the [Desk 18](../desk18/README.md)
clock files. Rendered local runs used the tenth saved RGB pair in
filename order as `--background`. Raw data stays outside Git.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m pytest -q tests/test_bounce_arrival.py tests/test_bounce_desk.py
python -m scripts.bouncing.arrival_score regular --first 120200 --count 8 --fps 20 --synthetic --out runs/desk/arrival120200.json
python -m scripts.bouncing.arrival_score confirm --first 121000 --count 8 --out runs/desk/arrival121000.json
python -m scripts.bouncing.arrival_replay --first 120400 --count 300 --modes prior regular
```

Each row gives two runs. Use `--transfer` on the second and the
specified `--fps` for rendered trials. Counts are per drive. The
`relative` role is the candidate. Only regular and confirm require
predictable frame spacing. All controls except prior use the
candidate timing unless explicitly testing another cadence.

| Study | First seeds | Count | FPS | Options |
|---|---|---:|---|---|
| pilot | 118100, 118200 | 7 | numeric | |
| screen | 118300, 118400 | 5 | 20, 30 | |
| check | 119000, 119200 | 10 | numeric | --reverse |
| render | 119400, 119500 | 9 | 30, 20 | --reverse |
| render | 119600, 119700 | 9 | 20, 30 | |
| render | 119800, 119900 | 7 | 30, 20 | --synthetic |
| regular | 120000, 120100 | 8 | 30, 20 | |
| regular | 120200, 120300 | 8 | 20, 30 | --synthetic |
| regular | 120800, 120900 | 8 | 20, 30 | --reverse |
| confirm | 121000, 121100 | 8 | numeric | |
