# Desk 33 · Did the hand move with the ball?

Ready can reject a release when the image directly above the ball
moves down with it. The arm stays in its existing hold. The next
attempt needs a fresh steady ball in view. There is no additional
operator setup or exposure delay by design. This change only affects
the waiting phase. No cameras or hardware were opened for this work.
Repeated physical bounces remain unverified.

## Decision and limits

[Desk 32](../desk32/README.md) found that lowering a ball by hand at
0.26 m/s often looked like a drop. In the first exposure of a fall the
two movements can produce the same ball displacement. The original
image controls had no fingers attached to the descending ball.

[Carry](../../../scripts/continual/bounce_carry.py) remembers a small
grayscale patch above the last steady ball in the registered table
view. Only when the original release detector fires does it compare
the current image at the held position and at the descending position.
The strip covers approximately 1.4 to 3.2 radii above the center.
A normalized correlation allows two pixels of localization error on
the resampled grid. Both patches need contrast of at least six gray
levels. A moving score of at least 0.80 beating the fixed score by
at least 0.065 clears the optical lock and the pending departure.
A new steady hold is then required. No joint command or training
label is created by a rejected cue.

Missing registration, a clipped patch, an unsuitable displacement
or weak texture leaves the original decision intact. The check detects
shared motion without identifying the object. A moving background or a hand
following a real release can also cancel a cue. Some fast hand moves
still pass. **Release from a steady hold. Avoid lowering the ball
through a green prompt.**

The bounded preview buffers carry unannotated grayscale frames in
memory. Drop logs store only the two scores, contrast, normalized
displacement and source and decision frame timestamps under
`onset.context`. The idle record uses `context`. Replay validates
frame association and recomputes the decision from these numbers.
It cannot independently verify the original image correlations.
Logs without context use their original detector.

## Rendered hand controls

[Controls](../../../scripts/bouncing/carry_audit.py) place a grip
behind the moving ball, vary orientation, phase, shutter, brightness,
jitter and noise, and use the real table detector with numeric wrist
marks. Half the seeds use 20 Hz and half 30 Hz. Every row is an
independent motion condition on the same set of initial draws. The
[renderer](../../../scripts/bouncing/grip_pixels.py) uses either four
local photo patches extracted from previous stationary poses or
procedurally drawn fingers. Compositing uses approximate blur and
rigid translations. There is no video of actual release dynamics.

In a preliminary 48-draw check with local grip patches over a
generated background, false starts on quick lowering fell from
45 to 17. Stationary-hand free drops stayed at 45 detections.
The table below uses new draws. Values are activations with the
previous detector and with the new comparison. The first six rows
are undesired activations.

| Motion | Grip patches on room photo 9, 64 draws | Drawn fingers, 48 draws |
| --- | ---: | ---: |
| Hold | 0 / 0 | — |
| Tremor | 0 / 0 | — |
| Lower at 0.13 m/s | 1 / 1 | 0 / 0 |
| Lower at 0.26 m/s | 59 / 16 | 46 / 16 |
| Lower 55 mm smoothly in 280 ms | 55 / 16 | 48 / 17 |
| Lower 55 mm accelerating over 160 ms | 59 / 12 | 48 / 20 |
| Free fall, stationary hand | 59 / 59 | 47 / 47 |
| Free fall, withdrawing upward | 59 / 59 | 47 / 47 |
| Free fall, hand follows down up to 19 mm | 59 / 51 | 48 / 40 |
| Free fall, no hand | 60 / 60 | 48 / 48 |

The 64 draws reuse four poses of one hand. These counts do not
estimate performance on different people or actual drops.

## Closed loop

[Matched fake-bus experiment](../../../scripts/bouncing/carry_score.py)
with the Desk 32 rim fit on both sides, no survey, two rendered
cameras and procedural fingers. The hand stays still, withdraws or
follows down for the first part of the fall. Both room panels use
saved clock traces and add 0.3 ms to table processing in the candidate
arm. Turn starts 235 ms after release, usually after first contact,
so its effect is mostly on follow-up tracking. The synthetic panel
uses equal processing delays and jittered clocks.

Each panel has 72 drops. A repeat requires at least two active
contacts above 10 mm/s upward speed with at least 45 mm rise each,
then a settled return. The first two column counts repeats on the
first two attempts of each drive group. Changed uses 36 transfer
draws. All comparisons are paired within panels.

| Panel and rule | Starts | Up first | Settled | Repeat | First two | Changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Room, previous | 65 | 49 | 64 | 26 | 16 | 16 |
| Room, context | 64 | 48 | 63 | 25 | 14 | 16 |
| Room, frozen with context | 64 | 48 | 63 | 25 | 14 | 16 |
| Room, fresh with context | 64 | 48 | 63 | 25 | 14 | 16 |
| Room, cold with context | 64 | 0 | 63 | 0 | 0 | 0 |
| Room, passive | 64 | 0 | 63 | 0 | 0 | 0 |
| Room, reset CL694 | 64 | 1 | 43 | 0 | 0 | 0 |
| Turn, previous | 62 | 49 | 61 | 22 | 13 | 11 |
| Turn, context | 57 | 44 | 56 | 21 | 14 | 11 |
| Turn, frozen with context | 57 | 44 | 56 | 21 | 14 | 10 |
| Synthetic, previous | 67 | 42 | 65 | 28 | 23 | 11 |
| Synthetic, context | 65 | 40 | 63 | 28 | 23 | 11 |

All nine challenged drops involved the hand following the ball.
The room panel gained one repeat and displaced two. Turn gained
five and displaced six. Synthetic gained two and displaced two.
No activation preceded the programmed release. Context reduces
false starts at a modest cost to genuine releases in these tests.
No repeat advantage over the frozen inverse is established.

An isolated CPU check on five local camera images, 100 repetitions
per image, measured median / p95 of 0.15 / 0.19 ms for grayscale
conversion and holding a patch, 0.29 / 0.40 ms for conversion and
the comparison against a 12 px translation. The closed loop models
a fixed cost and does not verify physical deadlines.

[Fake Ready test](../../../tests/test_bounce_desk.py) checks no
writes during a rejected descent, fresh acquisition, two later
drops, return, replay and checkpointing. The four older physical
records replayed with 251 verified exchanges and 186 marks. They
lack the image strips required to measure this detector on hardware.

## Reproduction

Use the project environment. Omitting the folder uses drawn fingers.
For each closed-loop panel add 100 to the first seed for transfer,
200 for 30 Hz or 300 for both, and use distinct output paths. The
photo files and recorded timings stay local.

```powershell
$photos = @(Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)
python -m scripts.bouncing.carry_audit hold tremor slow fast ease lurch fall open follow alone --first 160500 --count 64 --folder runs/visibility/held --background $photos[9].FullName
python -m scripts.bouncing.carry_audit slow fast ease lurch fall open follow alone --first 161500 --count 48
python -m scripts.bouncing.carry_score check --first 160000 --count 3 --fps 20 --reverse --background $photos[9].FullName --out runs/desk/carrycheck160000.json
python -m scripts.bouncing.carry_score turn --first 161000 --count 3 --fps 20 --background $photos[10].FullName --out runs/desk/carryturn161000.json
python -m scripts.bouncing.carry_score equal --first 162000 --count 3 --fps 20 --synthetic --out runs/desk/carryequal162000.json
python -m scripts.bouncing.rim_audit --panels (Get-ChildItem runs/desk/carrycheck160*.json).FullName
```
