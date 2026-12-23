# Desk 29 · How much lift arrived in time?

Ready now reports **lift at predicted arrival** alongside the peak lift.
No change to output, arming, motion limits, calibration or online updates.
The new effort experiments stay offline. Repeated physical bounces remain
unverified.

## Separating early movement from peak movement

In the strongest of four historical arm traces, the first three pitch
readbacks after activation showed no travel. At 133 ms, wrist flex
had moved about 0.26°, corresponding to roughly 1.1 mm of modeled
lift. At 200 ms the estimated lift was about 4 mm. The elbow remained
flat despite an eventual 7.03° target change. This trace predates Ready.
The exact time of contact is unknown. See [Desk 7](../desk07/README.md)
for the directional load model and the difference between initial drop
energy and sustained height.

The [new estimate](../../../scripts/continual/bounce_intercept.py) runs
after a drop. It uses the held height and visible fall at activation
to predict when the ball would reach the original paddle plane. It
subtracts the [blade alignment delay](../desk27/README.md) when resolved,
otherwise 1.25 observed frame periods. It interpolates blade height from
the measured joint angles relative to the held median. It never counts
an issued command as movement. A negative value means the blade lowered.

The UI marks an estimate **timing sensitive** when a timing shift of
±15 ms with blade alignment or ±30 ms with the period rule changes
the estimated height by at least 3 mm across that interval. These
ranges describe sensitivity only. In the combined check, only 53
of 95 simulated contact heights were inside the logged range.
Neither the estimates nor the bounds
prove contact. Motion during the fall, tilt, occlusion, a moving camera,
arm model error and an inaccurate gravity or delay estimate can all
move the actual crossing.

The field `summary.motion.crossing` includes delay source, crossing time
from activation, height and a 66 ms average vertical velocity. The UI
keeps the existing peak velocity. The local velocity estimate was too
noisy to use as evidence of an upward impact. The estimate is omitted
when pre-stroke or surrounding measurements are insufficient, timing
is discontinuous, held height varies too much, feedback jumps by more
than 6° in one read or predicted arrival falls outside 0–200 ms.

| Rendered panel | Drops | Activated | Estimated | Time MAE | Lift MAE | Median / p90 absolute lift error | Speed MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Room and turn | 144 | 112 | 107 | 7.34 ms | 1.02 mm | 0.71 / 2.21 mm | 33.5 mm/s |
| Independent delay | 144 | 137 | 130 | 16.42 ms | 1.27 mm | 0.81 / 2.54 mm | 37.2 mm/s |
| Both, fresh check | 120 | 99 | 95 | 20.32 ms | 1.89 mm | 1.04 / 4.26 mm | 46.9 mm/s |

The first two panels informed the display decision. The fresh check
includes the final feedback jump filter and the height sensitivity
range. The camera turn starts 235 ms after release, usually after first
impact, so it mainly challenges later image alignment. Independent
delivery delays cycle through 11, 66 and 37 ms by drive. Every estimate
had a simulated first contact on these draws. The reference height
is ball-center height at that contact less 26 mm, including any tilt
and radial offset. Surface speed uses the actual contact point. In the
combined panel the median estimated lift was 1.5 mm and median reference
height 0.68 mm. A period-only estimate had 23.84 ms timing MAE on 74
draws, compared with 7.90 ms on 21 draws with blade alignment. These
subsets differ in drive capability. No new devices were opened.

## Changing the table-trained effort

[CL694](../../cl694_encounter_repeat/README.md) had its first gains
after contact. We tested whether the drive along the initial paddle
normal needs a different scale on the loaded body. The
[experiment](../../../scripts/bouncing/drive_score.py) scales only
the axial coefficient of the acquired table reflex during readout.
Transverse steering, direct joint inverse, acknowledgement history,
recovery, follow-up timing and clipping remain intact. The opening
ends when the existing camera detector sees a rise. Its transition
is fallible. Each comparator carries its own history.

A repeat requires at least two contacts under active control with
upward speed above 10 mm/s and a rise of at least 45 mm each, plus a
settled return. Triples count three such contacts regardless of return.
All trials use the fake Sandbox bus. The first four studies and the
adaptation pilot use noisy paired marks and recorded camera clocks.

| Scale | 0 | 0.5 | 1 (Ready) | 1.5 | 2.5 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| After first visible rise, 96 draws | 37 | 39 | 41 | 39 | 39 | 38 |
| Opening only, separate 96 draws | 49 | 48 | 48 | 52 | 45 | 38 |

Opening at 1.5 gained four repeats and displaced none in selection.
On 120 fresh draws Ready scored 58 and 1.5 scored 54. Limiting the boost
to the first command scored 55, the first two 52 and skipping the first
55. A separate 168-draw check in reverse drive order gave 87 vs 85,
gaining nine and displacing seven. The net gain vanished without the
best drive group. Triples fell from ten to seven. Frozen and fresh
starts scored 81 each, cold zero, CL694 reset six and hold zero.

### Can the measured response select the scale?

[Opening gain](../../../scripts/continual/bounce_effort.py) uses the
response bank's virtual 1.5° step. The table coefficient of about
−0.052 maps a 2 m/s fall to approximately 0.10 m/s normal speed.
As predicted peak lift speed in the first 100 ms of the virtual step
falls from 140 to 60 mm/s, scale increases linearly from 1 to 1.5.
The forecast updates with encoder evidence. The probe never moves
a physical joint. No backpropagation or hidden physics input.

| Panel and role | Up first | Settled | Repeats | First two per group | Changed drives | Triples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Numeric, Ready | 88 | 137 | 58 | 17 | 29 | 6 |
| Adaptive | 89 | 137 | 62 | 18 | 32 | 6 |
| Current attempt only | 87 | 137 | 59 | 17 | 30 | 8 |
| Opposite gain | 83 | 136 | 54 | 17 | 29 | 8 |
| Equal response weights | 87 | 136 | 59 | 18 | 31 | 8 |
| Rotated joint priors | 89 | 137 | 61 | 18 | 31 | 8 |
| Frozen inverse | 88 | 137 | 60 | 18 | 31 | 10 |
| Rendered, Ready | 72 | 99 | 37 | 18 | 21 | 4 |
| Adaptive | 73 | 100 | 37 | 18 | 21 | 6 |
| Frozen inverse | 72 | 100 | 39 | 19 | 21 | 6 |
| Equal response weights | 73 | 99 | 36 | 17 | 20 | 9 |
| Fresh each drop | 72 | 99 | 36 | 17 | 19 | 8 |

Numeric trials activated on 140 of 144 drops. Adaptive gained six
and displaced two vs Ready. Removing the largest group gain left
three. The rendered panel used the saved table background and
reversed drive order, with 100 activations on 120 attempts. Adaptive
gained two and displaced two vs Ready. Against frozen it gained one
and displaced three. No premature starts in either panel. Neither
Ready nor adaptive scored a repeat on the rendered slow or wrist-only
drives. The frozen comparator still learns visual timing and motor
response preferences. Fresh resets both the table inverse history
and response bank between drops while retaining the previous pitch
strength. The rendered results do not support changing the live effort
mapping or claiming a gain from continued inverse fitting here.

## Reproduction

Use the local environment from the repository root. Each numeric
study has two runs. Add 100 to the first seed for the second run and
pass `--transfer`. For rendered studies also pass `--fps 20`, then
repeat both with 200 added to their seeds and `--fps 30`. Use separate
output files. The saved clock logs and room image stay local.
`--synthetic` and omitting the background allow independent runs with
different timing and imagery.

| Script in scripts.bouncing | Study | First seed | Count per drive | Additional flags |
| --- | --- | ---: | ---: | --- |
| drive_score | later | 150000 | 4 | |
| drive_score | first | 150200 | 4 | |
| drive_score | onset | 150400 | 5 | |
| drive_score | check | 150600 | 7 | `--reverse` |
| drive_score | adapt | 151400 | 6 | |
| drive_score, rendered | verify | 152000 | 5 | `--reverse --background $photo` |
| intercept_score, rendered | moving | 151000 | 6 | `--reverse --background $photo` |
| intercept_score, rendered | delay | 151600 | 6 | |
| intercept_score, rendered | combined | 152400 | 5 | `--reverse --background $photo` |

```powershell
$photo = @(Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)[9].FullName
python -m scripts.bouncing.drive_score adapt --first 151400 --count 6 --out runs/desk/driveadapt151400.json
python -m scripts.bouncing.intercept_score combined --first 152400 --fps 20 --count 5 --reverse --background $photo --out runs/desk/interceptcombined152400.json
$files = (Get-ChildItem runs/desk/interceptcombined152*.json).FullName
python -m scripts.bouncing.intercept_report @files
```
