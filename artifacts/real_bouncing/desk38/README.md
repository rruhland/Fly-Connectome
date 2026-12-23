# Desk 38 · A second lift for slow wrists

**Offline only.** The most informative old hardware run shows why the
paddle could look nearly stationary during a drop. The wrist took about
133 ms to show 0.26° of motion. With rendered 20 FPS images and the
wrist models below, the median time left from activation to first contact
was only 60 ms. A useful second stroke may still be possible if the
first impact gives the ball enough height.

## What can the logs tell us?

[Fit the wrist](../../../scripts/bouncing/wrist_response.py) by replaying
acknowledged goal changes from rest, with a 300 Hz integrator. Each
prediction uses the first reference and the issued targets. Only scoring
uses later measured angles, including terminal feedback if available.
The four traces supply 5, 31, 10 and 3 subsequent samples. Only trace
three reached a 4° upward goal. It showed 2.29° of wrist travel for a
4.84° target, with no elbow travel over about 300 ms despite a 7.03° target.
This observation alone cannot identify a mechanical stall, insufficient
output or faulty readback.

The closest of 8,316 candidate drives on trace three had a 10.5°/s
speed limit, 900°/s² acceleration, 60 ms extra lag beyond the simulated
10 ms exchange and 0.3° slack. Mean absolute error was 0.0102° versus
0.9143° for a stationary wrist. There were **184** models within 0.044°
of that error. They span speeds of 10–12°/s, accelerations of 80–900°/s²,
extra delays of 10–85 ms and slack of 0.1–1°. The closest fit gave errors
of 0.0176°, 0.1117° and 0.0858° on the other traces versus stationary
errors of 0.0176°, 0.0681° and 0.1758°. These short runs leave the
drive parameters poorly determined.

[Four test models](../../../scripts/bouncing/sluggish_score.py) sample
those alternatives at 20 and 30 FPS. The shoulder lift and elbow are
immobile in these scenarios. Pan and roll can still move. The broader
panels include loaded and responsive joints. The simulated SO-101
starts near the desk pose with a known joint mapping. Transfer perturbs
mounting, leverage, clearance and loaded offsets. These scenarios do
not establish the real torque, available power or response on another arm.

New practice and lift logs copy selected numeric register diagnostics
cached by LeLab at connection and the requested caps and speed. Each
completed write includes the applied output limits. The UI reports
the range for the pitch joints. A low cap on one axis can constrain all
five moving axes. These caps are limits on output, not a measurement of
delivered torque. Older logs lack this field. No extra bus reads, motor
settings or automatic arming were added.

## Controller

[Reuse](../../../scripts/continual/bounce_reuse.py) takes the strongest
upward increment **accepted** for each pitch joint from commands in
the opening 85 ms. It uses the next verified reference to measure each
step, so rejected portions of a learner request cannot become a second
stroke. After an optical rise, between 185 and 440 ms from activation,
it can ask again for that step. Stop at a predicted return crossing.
Keep stronger upward commands and axes with no opening lift unchanged.
A lowering request can reverse. The normal joint, rate, backswing and
travel limits still apply.

Require a zero pitch weight, which is the initial value or corresponds
to at most 0.65° of signed pitch travel about 100 ms after a sizeable
request on the last informative drop. Missing evidence retains the
last weight. The blend uses the current attempt's encoder-derived peak
upward speed from [Desk 37](../desk37/README.md). Use full strength
below 60 mm/s, fading linearly to zero at 120 mm/s. Reset the step
history at each drop. The CL694 inverse keeps updating on acknowledged
commands. The new rule uses no hidden contact or simulator state and
requires no calibration routine or backpropagation.

Ready saves `reuse1` and the affected exchange times before final clipping
in `summary.lift_reuse_ms`. Replay checks timing and command outputs.
It retains the earlier profiles for old recordings. Replaying four
archived hardware attempts verified 40, 136, 24 and 51 exchanges.

## Selection

On the same 144 numeric development attempts, delaying the first
recovery dropped repeats from 75 to 63. Increasing the opening lift
when response was weak gave 78 repeats but lost two triples. Reusing
the strongest proposed steps gave 79 repeats and preserved 23 triples.
On another 448 attempts the latter approach scored 188 versus 177 for
Desk 37. Using the wrist alone gave 184 and weighting by predicted
responsiveness gave 180.

Reusing acknowledged steps without the prior response condition raised
repeats from 220 to 239 in 616 further development attempts. Triples
fell from 50 to 47. All repeat gains occurred at zero pitch weight.
On the varied contact physics subset the unconditional version lost
four triples. Requiring zero weight preserved all 11 prior triples there
and raised repeats from 52 to 55. This subset informed the choice and
is excluded from evaluation.

## Evaluation

A repeat requires two or more assisted hits **and** a settled return.
A triple requires three or more and a settled return. Assisted means
an active controller, upward surface speed above 10 mm/s and at least
45 mm of subsequent ball rise. Passive hits may intervene. All attempted
drops count. The passive control scores zero assisted hits by definition.

| Simulated inputs | Attempts | Repeat returns, Desk 37 → new | Frozen | Fresh | Triple returns, Desk 37 → new |
|---|---:|---:|---:|---:|---:|
| Numeric, broad | 144 | 79 → 81 | 80 | 80 | 19 → 18 |
| Numeric, wrist | 128 | 46 → 61 | 49 | 49 | 8 → 9 |
| Rendered, broad | 96 | 38 → 37 | 37 | 36 | 6 → 6 |
| Rendered, wrist | 64 | 11 → 12 | 10 | 10 | 2 → 2 |
| Initial validation | 432 | 174 → 191 | 176 | 175 | 35 → 35 |
| Additional numeric, wrist | 128 | 47 → 55 | 50 | 50 | 15 → 15 |
| Additional rendered, wrist | 64 | 16 → 19 | 19 | 19 | 2 → 4 |
| Combined | 624 | 237 → 265 | 245 | 244 | 52 → 54 |

The initial comparison gained 18 repeat returns and lost one. There
were 410 triggers and 406 settled returns in each version. Removing the
pitch weight condition tied at 191 repeats but gave 34 triples and
405 settled returns. On the broad numeric draws a cold inverse got
one repeat, original CL694 reset got three and hold got zero.

On the 192 additional wrist draws the online policy scored 74 repeats
versus 63 prior, 69 frozen, 69 fresh, 2 cold and 0 passive. Rotating
the acknowledged action labels by one joint during inverse learning
scored **75**. Frozen keeps the table motor fixed. Fresh resets motor
memory and the response bank each drop while retaining the pitch weight.
These controls support the usefulness of the table prior and a feedback
rule. They do not demonstrate successful learning of joint identity.
Attempts within a run share history. Individual wins can reflect a
previous drop changing the next opening.

Across all 624 attempts, both policies acquired 624, triggered on 594
and settled on 590. First contacts above 10 mm/s increased from 389 to
394. Assisted hits rose from 766 to 814. There were 29 repeat gains and
one loss, with a net gain of 24 after dropping the best drive group.
Transfer repeats rose from 110 to 123. **Only three net repeat gains
came from the 224 rendered attempts** (65 to 68). The simulated scenes
include blur, noise, lighting changes, partial hand occlusion and two
camera streams. Synthetic scenes cannot establish live reliability.

On the rendered wrist draws at 20 FPS, 54 of 64 triggered. Only 12
had a first hit above 10 mm/s, with 8 repeat returns. At 30 FPS the
figures were 61 triggers, 37 upward hits and 23 repeat returns out of
64. Median time from trigger to initial contact was 60 versus 90 ms.
The two groups also differ in drop height, lag and random draws.

## Which delay matters?

A separate **128 matched rendered drops** used the new policy in every
column. Within each FPS group, keep the release, grip, camera cadence,
shutter phase, scene and simulated hardware draws fixed. Each treatment
starts with the same table prior and then learns from its own attempts.
The shutter treatment halves the integration window in both views while
keeping brightness and noise fixed. Delivery advances both views by
15 ms. Drive reduces the modeled command delay by 20 ms with the same
speed, slack and acceleration. Combined changes both camera terms only.

| Change | Triggered | Median lead, ms | Up at first hit | Repeats at 20 FPS | Repeats at 30 FPS | Triples |
|---|---:|---:|---:|---:|---:|---:|
| None | 119 | 84 | 62 | 16/64 | 29/64 | 9 |
| Shorter shutter | 120 | 93 | 80 | 23/64 | 36/64 | 15 |
| Faster delivery | 119 | 97 | 95 | 23/64 | 38/64 | 10 |
| Shorter drive delay | 119 | 84 | 93 | 24/64 | 38/64 | 12 |
| Combined camera changes | 120 | 107 | 103 | 35/64 | 43/64 | 16 |

Lead is measured from activation to first contact on triggered trials
with contact. Drive changes left every activation time unchanged.
Improving both camera terms raised repeat returns from 45 to 78. Getting
the observation earlier looks valuable even at a fixed FPS. These are
counterfactual settings. Real short exposures lost color under room
light and a 15 ms delivery saving has not been measured on either USB
camera. No physical camera or drive setting changed.

## Reproduction

Run from the repository root with the bouncing environment. The archived
wrist fit and recorded clocks require local numeric logs. Camera timing
uses paired timestamps from `fall.jsonl`, `observed.jsonl` and
`litmarks.jsonl` under `runs/ready`. Use `--synthetic` for a new
independent clock experiment when unavailable.

```powershell
python -m scripts.bouncing.wrist_response runs/ready/drops
python -m scripts.bouncing.sluggish_score gate --first 184000 --count 6 --reverse --out runs/desk/sluggishgate184000.json
python -m scripts.bouncing.sluggish_score arm --first 184800 --count 4 --fps 20 --synthetic --out runs/desk/sluggisharm184800.json
python -m scripts.bouncing.unwind_audit runs/desk/sluggishgate184000.json
```

[Scores](scores.csv) lists one row per role and panel. Run once per
distinct first seed using the flags in that row. Omit blank FPS. Use
`--synthetic` for a false recorded clock. Reverse changes template
order on broad panels. The fitted wrist grid rebuilds its own fixed
order from the FPS set. The new policy is `relative`, Desk 37 is
`prior`, `always` skips the pitch weight check, and `broken` rotates
labels. Early counts repeats in the first two drops per drive. Changed
counts repeats on transfer panels.

Run the separate sensitivity study with `timing`, count 8, seeds
185800 and 185900 at 20 FPS, then 186000 and 186100 at 30 FPS. Use
`--transfer` on the second and fourth. Here `prior` is the new policy
on unmodified delays and `relative` uses shorter exposures.

For development, numeric pairs start at the listed seed and add 100
for transfer. Rendered groups use 20 FPS for the pair then add 200
for another pair at 30 FPS.

| Study | Seed | Count | Input | Flags |
|---|---:|---:|---|---|
| pilot, opening, recall | 181200 | 6 | numeric | default |
| check | 181400 | 6 | numeric | reverse |
| test | 181600 | 4 | rendered | reverse, synthetic |
| fitted | 182000 | 9 | numeric | default |
| fitted | 182200 | 4 | rendered | reverse, synthetic |
| confirm | 182600 | 7 | numeric | synthetic |
| trace | 182800 | 8 | numeric | reverse, synthetic |
| render | 183000 | 4 | rendered | default |
| trace | 183400 | 5 | rendered | default |
| physics, challenge | 183800 | 6 | numeric | reverse |
