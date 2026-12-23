# Desk 15 · How much falling time is available?

All tests were offline. Ready keeps the [Desk 14](../desk14/README.md)
motor policy, timing correction, camera settings, authorization and
automatic return. Two changes affect the next attempt.

* [PersistentStreak](../../../scripts/bouncing/ready_views.py) gives the
  local search another chance when it would jump to a much smaller,
  distant object. When a regular mark has radius at least 15 px, the
  next 115 ms reject jumps beyond two radii horizontally or nine
  vertically to an object smaller than 74% of that radius. An absent
  mark stays absent. The last regular seed keeps its original timestamp.
* An optional [guide](../../../scripts/continual/bounce_guide.py) in
  the table preview suggests where to hold the ball. It uses the
  estimated 152 mm blade span and a 26 mm contact center offset. The
  target clearance is 23 cm when the median of recent camera periods
  exceeds 1/24 s and 20 cm otherwise. The ring leaves room at the top
  and follows the inverse registration. It disappears if registration
  fails, the scene changes or play starts. It changes color according
  to the existing hold detector. It supplies no position, command or
  gating signal to the learner. The user can release elsewhere.

## Recorded data and time budget

The six selected [earlier windows](../desk13/README.md) contain camera
marks with no measured drop height or exposure timing. For each window
take the median vertical gap between blade and ball and the median
ball radius in the six table frames ending at the reference frame.
Multiply their ratio by the 20 mm physical radius and subtract 26 mm.
The resulting estimates depend on perspective, sphere fit, grip and
blade center. A few marks may already include initial motion.

| Window | Usable pairs | Estimated clearance |
|---|---:|---:|
| observed 737 | 6 | 119 mm |
| observed 1136 | 6 | 89 mm |
| fall 807 | 6 | 108 mm |
| fall 868 | 6 | 137 mm |
| litmarks 3078 | 3 | 119 mm |
| litmarks 3134 | 3 | 93 mm |

These estimates motivate a sensitivity test. They cannot establish how
high a user really held the ball. With ideal free fall from rest, 10 cm
gives about 143 ms and 20 cm gives about 202 ms. In the Desk 14 rendered
20 FPS subset, 17 of 24 detections occurred around 167 ms. Of 36 draws,
two failed blade acquisition, ten never triggered, 13 had too little
time for the simulated drive after detection, one requested early lift
without an upward hit and ten hit moving upward. Late classification
uses the first target timestamp plus 10 ms and the drive queue delay.

## Which changes help?

The [offline harness](../../../scripts/bouncing/guide_score.py) keeps
the independent wrist observations, rendered table exposures, private
desk background and matched finite-blade simulation of Desk 14. The
first experiment tested a [noise-based release cue](../../../scripts/continual/bounce_quiet.py).
It estimates the median absolute deviation in each view while the
ball is held. A short, paired downward change must stand out from
both noise levels. On 54 pilot drops at 20 FPS, adding this to the
clutter fix advanced two triggers without gaining any repeats. In 240
fresh numeric sequences each of slow lowering, free fall and six other
negative controls, existing Ready triggered on six slow lowerings and
the extra cue on eight. Both detected 234 falls and stayed idle on
all other controls. **The extra cue stays offline.** The six false
starts also limit the earlier zero-error claim to its specific draws.
Avoid moving the ball down by hand once Ready recognizes a steady hold.

Isolating the clutter fix across 175 standard-height draws from the
pilot, guide and clutter panels, detections improved from 142 to 150,
settled returns from 140 to 148 and repeat-and-return from 25 to 29.
It gained four and lost zero repeats on these draws. In a separate
rendered no-drop test, both versions stayed idle on 133 acquired
sequences. Seven more failed blade acquisition. This does not negate
the numeric slow-lowering failures.

### Height and field of view

Adding a fixed height to every drop trades time for visibility. At
20 FPS on the same 45 rendered draws, five blade acquisitions failed
in every arm. The unchanged starting distribution was 17–23.5 cm.
The offsets below are evaluator interventions. All used persistent
tracking and independent motor memories.

| Extra height | Detected | Up at first hit | Repeats with return |
|---|---:|---:|---:|
| 0 | 38 | 9 | 4 |
| 2 cm | 35 | 12 | 6 |
| 4 cm | 29 | 14 | 4 |
| 6 cm | 21 | 12 | 2 |

Of the nine lost detections at +4 cm, three table balls and four wrist
balls crossed their view boundaries at the held position. On 126 numeric
draws without shutter blur, +4 cm displaced 15 repeats and gained 13.
This motivated a visible target with a margin.

In the guide simulation only the evaluator moves the initial ball.
It projects the suggested image location back through the simulated
camera and adds a placement error, retaining the original random
quantile. It never centers the horizontal release or gives the player
world coordinates. On 54 development draws at 20 FPS with ±15 mm
error the 23 cm and 20 cm guides both scored four repeats. The higher
guide scored 17 upward first contacts versus 13 but detected two fewer
drops. At 30 FPS with ±32.5 mm error, 20 cm scored 14 repeats on 32
draws versus 12 at 23 cm. We use the two settings as suggestions.

### Short releases compared with following the guide

Use fresh 25 regular draws at 20 FPS and 24 changed draws at 30 FPS.
Short starts sample 8.5–15 cm. Guided starts use the suggested image
location with ±32.5 mm error. The simulation assumes the user follows
the guide. It cannot test the ergonomics or infer true physical height.
A repeat needs two active rises of at least 45 mm at upward surface
speed above 10 mm/s, then settled recovery within 1.5°.

| Measure / 49 | Original short | Clutter fix, short | Clutter fix and guide |
|---|---:|---:|---:|
| Blade acquired | 46 | 46 | 46 |
| Release detected | 40 | 43 | 42 |
| Premature launches | 0 | 0 | 0 |
| First contact moving up | 6 | 6 | 22 |
| Assisted rises of 120–200 mm | 0 | 2 | 14 |
| Drops with three assisted rises | 0 | 0 | 5 |
| Settled returns | 39 | 42 | 41 |
| Repeats with return | 1 | 2 | 5 |
| Edge endings | 16 | 16 | 29 |

Compared with original short drops, four repeats were gained and none
lost. Late first hits fell from 34 to 16. On the first two draws after
drive changes, repeats increased from zero to three. The extra time
helps the initial stroke. Lateral escape is a major remaining loss.
The combined change scored two repeats at 20 FPS and three at 30 FPS.
These groups use different drives and cannot isolate frame rate.

### Matched learner controls

On an independent 12 changed 20 FPS and 14 regular 30 FPS draws, all
roles saw the same guide placement, with ±32.5 mm error. The original
tracker with online learning scored five repeats with return. Persistent
tracking changed acquisition from 18 to 21 and settled returns from
17 to 20 but tied on repeats. The persistent online learner scored
five versus four for each of a per-drop restart, frozen inverse and
rotated labels. Original CL694 motor, cold inverse and passive hold
each scored zero. All five online repeats came at 30 FPS. One gain
over frozen on this small set is weak evidence for motor credit. Public
feedback and the direct command interface remain unchanged. No
backpropagation or physical testing was used.

## Reproduction

Use the project Python, sibling fake Sandbox fixture and one BLAS
thread. Run the following from the repo root. Omit the background flag
for synthetic scenes. The private runs used the tenth local RGB pair
in filename order. Each command writes scores and simulated traces.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m scripts.bouncing.guide_score short --first 109000 --count 5 --spread .0325 --out runs/desk/short20.json
python -m scripts.bouncing.guide_score short --first 109100 --count 3 --transfer --fps 30 --spread .0325 --out runs/desk/short30.json
python -m scripts.bouncing.guide_score stress --first 107500 --count 240 --out runs/desk/motion15.json
python -m pytest -q tests/test_bounce_guide.py tests/test_bounce_desk.py tests/test_bounce_latency.py
```

| Study | First seeds | Count per profile | Options |
|---|---|---:|---|
| pilot | 107300, 107400 | 6 | Transfer on second |
| height | 108000, 108100 | 5 | Transfer on second |
| height | 108200, 108300 | 14 | Numeric, transfer on second |
| guide | 108400, 108500 | 6 | Transfer on second |
| clutter | 108600 | 5 | 30 FPS |
| guide | 108700 | 4 | 30 FPS, transfer, spread .0325 |
| negatives | 108800 | 20 | Seven scenarios |
| controls | 109200 | 3 | Transfer, spread .0325 |
| controls | 109300 | 2 | 30 FPS, spread .0325 |

For guide and short panels, `relative` is the 23 cm ring and `low` the
20 cm ring. `local` uses the clutter fix with the original placement.
`archived_clearance(Path("runs/ready"))` requires the original private
numeric tracks. No physical images or motor records are committed.
