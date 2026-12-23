# Desk 50 · Camera timing on a slow wrist

**Keep Ready's motor and release decisions unchanged.** Shorter exposure
and delivery together improved returns more consistently than changing
frame rate alone. A new paired image cue advanced some starts. The
guarded detector still fired on 42 of 432 rendered non-drops. It runs
only as an optional post-hold comparison. All trials were offline.
No new physical contact, acceleration, camera setting or arm response
was measured.

## Matched camera and drive timings

[Desk 49](../desk49/README.md) compared frame rates with different
drive groups. The [new evaluator](../../../scripts/bouncing/cadence_score.py)
holds the modeled arm, camera geometry, hand style, light, ball,
release pose, joint clearance, initial motor read phase and contact
physics fixed within each draw. We use the same four alternative wrist
fits from [Desk 38](../desk38/README.md). Shoulder lift and elbow have
zero modeled speed. This is a deliberately difficult family consistent
with a short trace, not an identification of the actual arm. The four
command queues take 35, 45, 70 or 95 ms including a nominal 10 ms
exchange. The prompt comparisons remove 25 ms from the simulated
drive queue on all axes without changing acceleration, slack or speed.

The two timing sources are paired host timestamps from the desk
cameras. The nominal 20 FPS table streams have median gaps around
48 ms with occasional 64 ms intervals. The 30 FPS stream has a
32 ms median and some 48 ms intervals. We replay both clocks with
their skew and gaps. The raster images use the same background and
light changes across treatments. The fast software mode flag stays
constant. The simulated person aims for the same 20 cm guide at both
rates, giving 155–241 mm of actual simulated clearance in this panel.
Ready normally suggests 23 cm at low FPS. Its guide is unchanged.

Long optics use 10–15 simulation ticks of shutter history and 39 ms of
capture delay. Short optics use 7–10 ticks and 24 ms. A tick is 1/300 s.
The renderer integrates the moving ball over those ticks. Brightness
and noise distributions stay fixed. Faster exposure in a dark room
can lose color in practice. This is a timing sensitivity experiment.
The recorded clocks do not identify either camera's true exposure or
sensor delay. Frame loss, jitter and detector noise can occur on
different samples when the schedule changes.

| 128 identical drops per row | Triggered | Median lead, ms | Queue late | First hit up | Repeat | Three-hit |
|---|---:|---:|---:|---:|---:|---:|
| 20 FPS, long | 110 | 63 | 48 | 27 | 19 | 5 |
| 30 FPS, long | 117 | 73 | 50 | 32 | 27 | 3 |
| 20 FPS, short | 116 | 84 | 30 | 71 | 41 | 11 |
| 30 FPS, short | 116 | 94 | 17 | 75 | 39 | 11 |
| 20 FPS, long, prompt drive | 110 | 63 | 26 | 71 | 34 | 7 |
| 30 FPS, short, prompt drive | 116 | 94 | 3 | 107 | 61 | 12 |

Lead is time from activation to first impact among triggered contacts.
Queue late counts those with lead no longer than the modeled command
delay, even before considering slack, acceleration or the chosen action.
Up requires upward paddle speed over 10 mm/s at the first contact. A
repeat requires two active contacts at that speed with rise of at least
45 mm each, followed by a settled return. Three-hit requires three.
Passive contacts can intervene. All return counts use full denominators.

At 20 FPS shorter optics gained 25 repeats and lost three. At 30 FPS
they gained 18 and lost six. Changing just the recorded clocks from
20 to 30 FPS gained eight repeats on net with long optics but lost two
with short optics. A 25 ms drive reduction gained 15 and 22 repeats
respectively, with no displaced repeats in either comparison.
The prompt 30 FPS drive gained only one net three-hit return. Faster
first response leaves a separate problem of sustained lift and aim.

The [audit](../../../scripts/bouncing/cadence_audit.py) also checks
for an upward wrist readout at least 0.2° from its activation sample
by the first hit. Only 6 of 128 trials met that threshold at 30 FPS
with short optics despite 75 upward contacts. A near-zero displacement
at the last encoder sample before contact is weak evidence of zero
contact speed. The simulated readout includes noise and quantization.

### Separate blur and capture delay

We repeated the test with **112 fresh draws** in another archived room
view. Each row shares its 56 draws within a clock. The numbers below
are repeat returns. The shutter treatment changes only integration
time. The delivery treatment changes only the assumed capture delay.

| Recorded clock | Long baseline | Shorter shutter | Earlier delivery | Both |
|---|---:|---:|---:|---:|
| 20 FPS | 11 | 17 | 12 | 21 |
| 30 FPS | 8 | 15 | 13 | 18 |

The combination gained 21 and lost one across the two groups. The
split panels use different draws at different rates. Only the first
table supports a direct comparison between frame rates.

## Earlier paired release

[Boundary](../../../scripts/continual/bounce_cadence.py) compares both
lower silhouettes to their preceding steady hold before that reference
can refresh. It measures midpoint motion and widening in units of
the held radius. The leading edge estimate adds half the width change
to the midpoint shift. It requires fresh distinct wrist exposures,
at most 50 ms skew, plausible motion order, agreement with both marks
and a stable paddle. The previous context check can veto a cue. The
guarded version also requires stationary or retreating texture for new
cues and rejects apparent attached motion on ordinary cues using
[Desk 46](../desk46/README.md). It never supplies a synthetic ball center.

The first 128 timing draws were reused for development, half at each
clock. At 20 FPS the paired version advanced five activations by a
median 47 ms and raised repeats from 12 to 14. Requiring separation
got 13. At 30 FPS all three got 20. The 30 FPS development baseline
inherits its own history, unlike the 30 FPS timing intervention which
starts every draw from the 20 FPS baseline history.

In the first [rendered hand challenge](hands.csv), the paired cue
increased non-drop triggers from 76 to 89 in 432 trials. Requiring
positive evidence of separation gave 77. We then included the
attached-motion veto on a new set of 48 seeds per case. Each case
uses the same seeds across methods. Rooms, hand cutouts and the
simplified wrist background recur. Counts include failed acquisitions.

| Second hand challenge | Detected / 192 drops | Earlier vs Ready | False starts / 432 non-drops |
|---|---:|---:|---:|
| Ready | 178 | 0 | 94 |
| Paired | 178 | 25 | 98 |
| Require separation | 178 | 19 | 94 |
| Guarded | 174 | 19 | 42 |

All four lost detections with guarded came when the hand briefly
followed the released ball. The challenge includes rapid lowering and
braking. These counts do not estimate field rates or certify hand clearance.

## Online controls and next measurement

On 96 new rendered draws with independent histories the guarded
detector gave 84 activations versus Ready's 87. All activated trials
in these two roles returned to the drop pose. Eleven guarded cues
arrived earlier. There was no extra processing cost modeled for the
candidate. Actual runtime and reliability remain unverified.

| Role | First hit up | Repeat | First two | Changed grip | Three-hit |
|---|---:|---:|---:|---:|---:|
| Ready | 28 | 24 | 12 | 12 | 3 |
| Guarded | 35 | 29 | 14 | 14 | 4 |
| Veto only | 29 | 25 | 13 | 12 | 3 |
| Separation only | 35 | 29 | 14 | 14 | 4 |
| Guarded, frozen inverse | 29 | 25 | 11 | 13 | 4 |
| Guarded, fresh inverse and response | 29 | 25 | 11 | 13 | 4 |
| Guarded, rotated labels | 37 | 31 | 15 | 15 | 3 |
| Guarded, cold inverse | 0 | 0 | 0 | 0 | 0 |
| Table reset | 0 | 0 | 0 | 0 | 0 |
| Passive | 0 | 0 | 0 | 0 | 0 |

First two and changed grip count repeats on those subsets. The
candidate gained five repeats against Ready and lost none. Removing
the best group leaves three. Against frozen it gained four and lost
none, but rotated action labels beat it by two. The results support
the acquired controller on this family. They do not isolate a benefit
from correct online joint associations.

[Post-hold replay](../../../scripts/bouncing/profile_comparison.py)
adds a guarded timing comparison to the existing bounded camera
prefix. It rejects mismatched Ready replays. The new field records
only timestamps, cue and veto count. It neither arms nor changes
targets, motor limits or learning. On the next attended run compare
the actual frame and feedback timing, then check whether a guarded
cue would have preceded the first lift. None of the old physical
traces has the required paired color history.

## Reproduce

[Panel seeds](panels.csv), [scores](scores.csv) and [paired changes](pairs.csv)
use local clock logs and zero-based sorted room indices. Use --transfer
for transfer rows. Timing and boundary panels use room 9. Split and
control panels use room 10. Run once per row, then audit each study
separately. The paired changes exclude the largest drive-group gain
in without_best. Timing prior and relative are 20 FPS long and 30 FPS
short. Split prior and relative are long and short at the same clock.
Boundary relative is paired. Controls relative is guarded.

```powershell
$env:MUJOCO_GL = "glfw"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$room = (Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)[9].FullName
python -m scripts.bouncing.cadence_score --study timing --first 223600 --count 8 --background $room --out runs/desk/example.json
python -m scripts.bouncing.cadence_audit runs/desk/example.json
python -m scripts.bouncing.smear_audit --boundary --first 224000 --count 48 --hands runs/visibility/held --background $room --out runs/desk/example.csv fall open follow alone hold tremor slow fast ease lurch plunge dash brake
```

Repeat the hand challenge with first seed 224700 and room 10. The
first set predates guarded and excludes its output. The observations
and learner inputs in these experiments are public camera marks and
images, encoders and references. Only the evaluator sees contact
truth, actual release, grip parameters and the simulated drive.
No backpropagation or hardware access is required.
