# Desk 27 · How late is the paddle image?

Ready now estimates the timing of the table camera relative to joint
feedback from the motion of the red paddle. **Only the post-drop display
and logs change.** The motor experiments below used a fake bus. No arm
or live camera was accessed. Repeated physical bounces remain unverified.

## Timing from ordinary drops

[Alignment](../../../scripts/continual/bounce_sync.py) compares the
registered vertical position of the red face with the height from the
arm model evaluated on measured encoders. It uses the known approximate
152 mm face diameter, subtracts each stream's held median and fits one
local scale and time shift. The two streams need independent timestamps.
Only measured positions enter the fit. Targets and ball positions are
excluded.

For each delay from 0 to 100 ms in 2 ms steps, interpolate the encoder
path at the earlier camera times. Use the same frames for every delay.
Fit the scale with three reweighted least squares passes and a prior
toward unit scale. Minimize absolute residuals capped at 6 mm.
The loose version needs at least three held points on each clock,
seven later blade marks, 9 mm of span on both paths, limited hold
variation, continuous joint history and a good fit. A monotone rise
can trade scale for time shift. The deployed version also requires an
encoder reversal of at least 6 mm on both sides of a peak or trough.
The band within 0.25 mm of best loss must be at most 30 ms wide and
exclude the ends of the search. Its width measures ambiguity in this
fit. It is not a statistical confidence interval.

After hold, the result appears as **Image lag** in the practice window.
The saved field `summary.motion.image_sync` contains delay, scale,
number of overlapping frames, band width and median residual. A null
value leaves observation duration on screen. If available, subtract
the fitted delay from the initial held-height free-fall estimate and
save the result in `summary.approach.aligned_fall_ms`. This is a
retrospective estimate. The paddle may have moved before contact.

### Validation

The [simulation](../../../scripts/bouncing/sync_score.py) renders
both camera streams with the [Desk 26](../desk26/README.md) detectors.
It also averages the projected blade center over the same shutter
history as the table ball. The rendered ellipse uses that center.
This approximates exposure without rendering rotational blade blur.
The comparison delay is the configured delivery delay plus half the
span of that history, rounded to ms. The 300 Hz scene update can add
up to one integration tick of timestamp discretization. The simulated
encoder reads are instantaneous. Actual joint read timestamps, grip
flex, rolling shutter and depth motion can bias alignment.

The first loose fit returned 93 estimates on 140 activations with
stationary synthetic views. Median absolute error was 3 ms. With a
saved room image and a table turn 235 ms after release, 46 of 114
activations produced estimates. Median error was 6 ms and the maximum
was 48 ms. Several near-zero lag estimates came from slowly moving
drives. These development trials motivated the reversal and band checks.

| New rendered trials | Draws | Activated | Loose fits / over 20 ms | Strict fits / over 20 ms | Strict median / max error, ms |
|---|---:|---:|---:|---:|---:|
| Static, synthetic jitter | 120 | 107 | 62 / 0 | 37 / 0 | 2 / 10 |
| Saved room, camera turn | 144 | 110 | 41 / 5 | 20 / 0 | 3 / 18 |
| Independent delivery delay | 144 | 137 | 81 / 3 | 42 / 0 | 3 / 9 |

The last panel cycles 11, 66 and 37 ms of delivery delay by drive
group at each frame rate. Other panels use the usual drive-specific
camera delays. The turn panel uses one saved table background with
a partial second paddle and ball. The wrist background is synthetic.
Only 99 of 354 activated draws provided sufficiently distinct motion.
Weak or stalled actuators are particularly hard to measure this way.

| First contact timing MAE, ms on the same strict fits | Unadjusted | Subtract 1.25 frame periods | Subtract fitted lag |
|---|---:|---:|---:|
| Static | 46.59 | 6.24 | 5.78 |
| Room and turn | 52.25 | 7.25 | 7.75 |
| Independent delay | 48.43 | 19.00 | 7.67 |

Errors compare the estimated arrival at the starting plane with the
first actual simulated contact. The period multiplier was selected on
the stationary development panel. Only the fitted lag uses later
measurements in this table. Reusing the last three fits' median on a
new draw is a different question. With changing delivery delay it gave
24.03 ms MAE versus 19.92 ms for the period estimate on 90 comparable
draws. The four historical hardware logs predate registered desk marks.
The log with measurable wrist lift had no visible blade marks after
activation. No physical offset has been established.

### Does a prior fit improve the next stroke?

In a separate experiment each role carries its own latest three
accepted fits, with no explicit signal when the drive changes. After
the first usable fit, advance the table player's predicted deadlines by
the median delay less 0.45 frame periods already used for exposure
projection. Clamp the additional lead to 0–3 table ticks. The fixed
control uses 1.25 frame periods with the same eligibility rule in its
own history. First contact and the following strokes use the same
adjustment. No simulator timestamps or outcomes reach the motor.

| 96 draws each | First up | Repeats with recovery | Gained / displaced | First two per group | Changed drives | Three assisted |
|---|---:|---:|---:|---:|---:|---:|
| Usual delays, Ready | 67 | 40 | — | 19 | 21 | 7 |
| Previous fits | 67 | 40 | 5 / 5 | 18 | 20 | 5 |
| Period rule | 68 | 40 | 6 / 6 | 17 | 20 | 4 |
| Frozen inverse, previous fits | 67 | 39 | 5 / 6 | 17 | 20 | 4 |
| Independent delays, Ready | 58 | 28 | — | 15 | 14 | 2 |
| Previous fits | 54 | 30 | 4 / 2 | 15 | 15 | 2 |
| Period rule | 54 | 30 | 4 / 2 | 14 | 15 | 3 |
| Frozen inverse, previous fits | 53 | 28 | 3 / 3 | 14 | 13 | 2 |

The prior-fit rule moved deadlines in 83 and 65 draws respectively.
The two extra repeats on independent delays disappear on removing the
strongest drive group. Keep the new alignment out of active control.

## Motor capability and control

Among 356 activations across the five Desk 26 automatic vision panels,
204 reached a third contact. In 115 cases the third contact had active
control and upward speed above 10 mm/s but the ball rose less than
45 mm. Counts here use the previous repeat criterion of two assisted
rises at least 45 mm high with surface speed above 10 mm/s and return
to within 1.5° of home. A triple counts three assisted rises, regardless
of return. Initial drop energy can contribute to all of these scores.

The [drive experiment](../../../scripts/bouncing/capacity_score.py)
changes simulated actuation only. The controller uses the same table
prior, paired noisy numeric marks, recorded camera clock spacings,
30 Hz commands, joint limits and feedback learning in each run. Each
intervention starts over with its own memory, then carries experience
across the same sequence of drives. Scaling existing speed preserves
a zero speed. The hypothetical 35 and 70°/s groups instead give every
pitch joint that speed in both directions and set the common
acceleration to reach it in 50 ms. A shorter lag halves the extra
actuator delay while keeping the fixed 10 ms queue component.

| 192 draws, 186 activations each | First up | Third contact | Returned | Repeat with recovery | Gained / displaced | Three assisted |
|---|---:|---:|---:|---:|---:|---:|
| Original drives | 135 | 109 | 184 | 82 | — | 9 |
| Double speed | 136 | 105 | 184 | 79 | 8 / 11 | 6 |
| Double acceleration | 127 | 105 | 183 | 79 | 14 / 17 | 9 |
| Double both | 123 | 100 | 183 | 74 | 16 / 24 | 6 |
| Halve extra lag | 149 | 105 | 182 | 96 | 25 / 11 | 13 |
| All pitch axes at 35°/s | 143 | 88 | 186 | 86 | 28 / 24 | 3 |
| All pitch axes at 70°/s | 122 | 76 | 186 | 68 | 19 / 33 | 6 |
| 35°/s and shorter lag | 149 | 88 | 186 | 92 | 34 / 24 | 10 |
| 70°/s and shorter lag | 117 | 88 | 186 | 77 | 31 / 36 | 13 |

Halving lag improved repeats from 39 to 47 on ordinary drives and
43 to 49 on changed drives. The first two draws per drive fell from
19 to 18. With double speed and acceleration the median surface speed
at second contact rose from 55.5 to 74.5 mm/s but at third contact it
fell from 43 to 4.5 mm/s. Which balls survive to third contact also
changes. These simulated capabilities do not establish a real output
limit, motor delay or achievable speed.

### Can clipping explain the loss of later rises?

[Internal target correction](../../../scripts/continual/bounce_windup.py)
addresses accumulation across the table player's two internal updates
per command. The table bus already rounds and limits increments before
desk amplification. After an acknowledged exchange, copy that internal
bus target back to the three internal pitch references. Leave physical
feedback and the issued learning labels unchanged. In a 144-draw pilot
this raised repeats from 66 to 69. Correcting only lift scored 67,
only lowering 65, half the gap 67, replacing both internal targets with
the real acknowledged target 67, shifting both equally 62 and clearing
only when actual lift was rejected 66.

| Fresh 240 draws | First up | Returned | Repeats | First two per group | Three assisted |
|---|---:|---:|---:|---:|---:|
| Ready | 155 | 231 | 106 | 35 | 8 |
| Internal correction | 154 | 231 | 108 | 39 | 13 |
| Frozen inverse with correction | 153 | 232 | 114 | 42 | 13 |
| Fresh each drop with correction | 153 | 232 | 113 | 42 | 11 |
| Cold with correction | 2 | 228 | 1 | 0 | 0 |
| CL694 reset | 25 | 158 | 10 | 1 | 0 |
| Passive | 0 | 228 | 0 | 0 | 0 |

The median maximum internal gap was 3.73°. Correction gained 11
repeats and displaced nine. The gain vanished without the strongest
group. Changed drives scored 53 versus 50 for Ready and 55 frozen.

[Reducing upward increments](../../../scripts/continual/bounce_dose.py)
as measured total pitch lift passed 1.5° scored 39 repeats versus
43 unchanged on 96 numeric draws. Starting at 0° or 3° scored 31
and 42. Allowing reduction to zero scored 37, reducing by axis 39,
using target lift 36 and scaling all lifts by 0.4 scored 33. With
the hypothetical 35°/s and 70°/s drives, measured taper scored 13
versus 18 and 15 versus 17 respectively on separate 48-draw panels.
Neither motor intervention enters Ready. The tests support measuring
timing and effort independently. They show no repeatable learning
advantage over the matched frozen motor.

## Reproduction

From the project Python environment, with the sibling Sandbox fake
fixture and private `runs/ready` clock logs available. Use separate
output paths for each invocation. Synthetic clock runs need no saved
logs. The background runs use the tenth local RGB pair in filename
order. The raw images and local motor records stay outside git.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$photo = @(Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)[9].FullName
python -m scripts.bouncing.sync_score moving --fps 20 --first 146000 --count 6 --reverse --background $photo --out runs/desk/syncmoving146000.json
python -m scripts.bouncing.capacity_score lag --first 144000 --count 8 --out runs/desk/capacitylag144000.json
python -m scripts.bouncing.windup_score check --first 144600 --count 5 --out runs/desk/windupcheck144600.json
python -m scripts.bouncing.dose_score pilot --first 145000 --count 4 --out runs/desk/dosepilot145000.json
```

The numeric drive studies use no FPS flag. For all nine drive modes
use 144000 and 144100, eight draws per drive. Pass `--transfer --reverse`
on the second. Use the same flags for the second dose pilot at 145100.
Run dose strong on 145000 and quick on 145100 with the respective flags.
For windup pilot use 144200 through 144500 in steps of 100 with three
draws per drive. For check use 144600 through 144900 with five. In
each group of four, transfer on the second and fourth and reverse the
third and fourth.

For each rendered sync study add 0, 100, 200 and 300 to the first
seed. Use 20 FPS for the first two and 30 FPS for the last two.
Pass `--transfer` on the second and fourth. Apply the additional flags
in each row to all four panels.

| Study | First | Count | Additional flags |
|---|---:|---:|---|
| still | 145200 | 6 | |
| turn | 145600 | 6 | `--reverse --background $photo` |
| moving | 146000 | 6 | `--reverse --background $photo` |
| delay | 146400 | 6 | |
| fixed | 146800 | 5 | `--reverse --synthetic` |
| carry | 147200 | 4 | `--reverse` |
| change | 147600 | 4 | |

```powershell
$panels = (Get-ChildItem runs/desk/syncmoving*.json).FullName
python -m scripts.bouncing.capacity_audit sync @panels
$drives = (Get-ChildItem runs/desk/capacity*144?00.json).FullName
python -m scripts.bouncing.capacity_audit drive @drives
$panels = (Get-ChildItem runs/desk/windupcheck*.json).FullName
python -m scripts.bouncing.headroom_audit @panels
python -m pytest -q tests/test_bounce_sync.py tests/test_bounce_desk.py
```
