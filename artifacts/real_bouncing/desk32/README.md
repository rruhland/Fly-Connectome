# Desk 32 · Recover the visible paddle rim

Ready uses a new table-camera fit when a red object overlaps the
paddle. The release thresholds, arming, joint limits, learner and
checkpoint format are unchanged. The prompt now warns about lowering
the ball by hand. All testing was offline. Physical timing and repeated
bouncing remain unverified.

## Why the trigger went missing

The [Desk 31](../desk31/README.md) panel had six failed blade
acquisitions and 14 more attempts with no release. Replaying the
[marks](../../../scripts/bouncing/trace_score.py) showed a mix of
problems. In several high holds the wrist could not see the ball.
In one rendered sequence the apparent blade center jumped from row
406 to 379 and back as the ball fell. That cleared the hold. In two
others the outline disappeared throughout the descent. The stored
background includes a red object near the bottom of the image.
Superimposing a paddle can merge the two silhouettes, distort the
estimated half-span and move the suggested release height.

Separate [archived marks](../../../scripts/bouncing/dip_audit.py)
show different failures. In the two lit windows the last short pause
did not provide the required 180 ms of steady sightings. In fall 807
the ball disappeared from both cameras after the hold. These are
historical marks without raw synchronized video. The new fit cannot
recover those missing pixels or verify that clutter caused the old
hardware misses.

## Outline estimate

The [rim fit](../../../scripts/continual/bounce_rim.py) retains the
whole ellipse when at least 48 of 64 sampled directions have red at
85% of the radius and background at 115%. Otherwise it separates
long arcs at indentations at least five pixels deep. An alternative
ellipse needs plausible extent and shape, a visible boundary inside
the sensor, support on at least 42 directions and at least nine more
directions than the original. The search is bounded to six contours
and five indentations per contour. The previous output remains the
fallback, including an absent detection. Multiple paddle-like objects
can still be ambiguous. No stored room model or camera geometry is
needed.

[Pixel audit](../../../scripts/bouncing/rim_audit.py), 180 trials per
row. Error is the Euclidean distance between estimated and true
(center x, center y, half-span) in pixels. Missing results are excluded
from the large-error column. The two photo rows use private snapshots
of the same room. The first four rows use generated scenes.

| Condition | Acquired, old / rim | Within 5 px | Over 10 px |
| --- | ---: | ---: | ---: |
| Plain | 180 / 180 | 180 / 180 | 0 / 0 |
| Round red object touching blade | 161 / 179 | 3 / 133 | 133 / 26 |
| Red grip touching blade | 90 / 179 | 21 / 174 | 67 / 3 |
| Foreground occlusion | 179 / 179 | 131 / 132 | 5 / 4 |
| Room photo 9 | 165 / 175 | 101 / 136 | 45 / 21 |
| Room photo 10 | 175 / 179 | 105 / 136 | 53 / 26 |

Neither fit detected a blade in 360 isolated round-object or grip
controls. Applying both fits to all 11 original table images produced
identical outputs, including four absent detections. These images
have no measured truth. The improvement comes from tests with known
overlaps. With one OpenCV thread the median detector time for red
grips went from 1.63 to 2.06 ms and p95 from 2.22 to 2.51 ms.

## Closed loop

[Camera comparison](../../../scripts/bouncing/rim_score.py) with
CL694, two rendered views, 20 and 30 Hz, exposure blur, changing gain,
dropouts, recorded host clocks, loaded drives and changed grip profiles.
The new detector is used for both initial acquisition and tracking.
We charge an extra 0.5 ms for every table frame, including unchanged
fits. Only the evaluator knows the simulated release and contacts.

Fresh check, 96 attempts across 24 drive groups with photo 9. All
roles use the same placement error draw relative to their own guide.
A corrected blade scale can therefore change the actual drop height.
The panel does not simulate moving down to a second suggested ring.
A repeat requires at least two active contacts with upward speed above
10 mm/s and rise of at least 45 mm each, then settled return. First two
counts repeats on the first two attempts per drive group. Transfer
uses the 48 changed-profile attempts.

| Controller | Starts | Up first | Settled | Repeats | First two | Transfer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior fit, online | 76 | 54 | 76 | 30 | 16 | 16 |
| Rim, online | 85 | 65 | 84 | 36 | 18 | 22 |
| Rim, frozen inverse | 85 | 65 | 84 | 37 | 19 | 22 |
| Rim, fresh inverse and response window | 85 | 65 | 84 | 37 | 20 | 22 |
| Rim, cold | 85 | 0 | 84 | 0 | 0 | 0 |
| Rim, passive | 85 | 0 | 83 | 0 | 0 | 0 |
| Rim, reset CL694 | 85 | 2 | 64 | 1 | 1 | 0 |

Blade acquisition rose from 92 to 95. Estimates within five pixels
rose from 52 to 84 and errors over ten fell from 32 to six. Steady
holds rose from 82 to 92. Mean activation delay among starts was
125.6 vs 126.0 ms. The benefit was better acquisition and geometry.
The new fit gained nine repeats and displaced three. Removing the
best drive group leaves a net gain of three. All 12 changed results
first diverged in issued targets before the prior's first contact.
Triples fell from five to three. Compared with the frozen inverse,
online gained zero repeats and lost one. There is no new evidence of
an online learning advantage.

- On photo 10 we held the simulated drop position identical across
  roles and turned the table camera starting 235 ms after release,
  usually after first impact. In 72 attempts the new fit lost one
  blade acquisition but reduced errors over ten pixels from 29 to
  two. Activations rose from 65 to 68, first upward hits from 42 to
  43, settled returns from 63 to 67 and repeats from 24 to 25.
  Seven gains and six losses leave zero net after removing the best
  drive. Frozen scored 25. The initial geometry scores precede the
  camera turn. The whole-drop results include it.
- On 72 clean synthetic scenes with jittered clocks, both got all
  72 estimates within five pixels and 42 upward first contacts.
  Repeats fell from 31 to 30 with one gain and two losses. Even a
  small processing delay can change which image reaches a read.
- No policy activated before the programmed drop in those panels.

## Hand and release controls

[Motion controls](../../../scripts/bouncing/rim_controls.py) rendered
the table over photo 9 with a numeric wrist, no arm transport, 48
draws per condition. Both acquired 45 blades per condition, with
different misses. Both had zero starts on empty views, stationary holds,
tremor and disappearance. Shake produced one old and zero new starts.
Lowering at 0.13 m/s produced three each, with one new and one lost.
**Lowering at 0.26 m/s triggered 44 old and 41 new starts.** Free fall
triggered 45 and 42. These tests move the ball along a hand-like path
without rendering fingers. The system cannot reliably distinguish
fast hand lowering from release. Once the prompt is green, release
from stillness. Detecting separation from the hand is an open problem.

## Reproduction

Run in the project environment. The local images and timings stay
private. For each panel add 100 to the first seed for transfer, 200
for 30 Hz and 300 for both, with distinct output paths. The check
starts at 156500 with four draws per drive. Turn starts at 157000
with three, photo 10 and reversed order. Synthetic starts at 158500
with three, no image and reversed order. The exploratory replay of
Desk 31 used the old seeds without charging extra frame time and is
excluded from the check.

```powershell
$photos = @(Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)
python -m scripts.bouncing.rim_audit --folder runs/visibility/held
python -m scripts.bouncing.rim_controls hold empty vanish shake lower tremor fast fall --background $photos[9].FullName
python -m scripts.bouncing.rim_score check --first 156500 --count 4 --fps 20 --background $photos[9].FullName --out runs/desk/rimcheck156500.json
python -m scripts.bouncing.rim_score turn --first 157000 --count 3 --fps 20 --reverse --background $photos[10].FullName --out runs/desk/rimturn157000.json
python -m scripts.bouncing.rim_score pilot --first 158500 --count 3 --fps 20 --reverse --synthetic --out runs/desk/rimpilot158500.json
python -m scripts.bouncing.rim_audit --panels (Get-ChildItem runs/desk/rimcheck156*.json).FullName
```
