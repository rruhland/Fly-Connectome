# Desk 14 · How much does the shutter cost?

[Desk 13](../desk13/README.md) tested pixels for release and numeric
camera marks for play. Here the table image depends on the movement
the learner actually requested on the fake bus. A distorted sighting can
change the target, the collision and the next exposure. The experiment
keeps the [CL694](../../cl694_encounter_repeat/README.md) prior and
[Desk 11](../desk11/README.md) motor update, with no backpropagation.
All runs were offline.

## Changes in Ready

* The orange table tracker [Streak](../../../scripts/bouncing/ready_views.py)
  searches for a local, lower-saturation silhouette when the normal mark
  disappears, jumps far away or changes size sharply. The search needs a
  regular sighting of radius at least 15 px in the preceding 115 ms.
  A recovered center comes from contour moments and keeps the previous
  radius. The wrist detector and the steady hold requirement are unchanged.
* [ExposureClock](../../../scripts/continual/bounce_exposure.py) accounts
  for a part of the exposure between the average ball position and
  camera readout. After release, a measured descent greater than 4 mm
  over 15–65 ms extends the existing ballistic projection by 45% of
  that interval. The total projection stays below 90 ms. Blank samples
  still clear the clock. Held images, rising segments, isolated samples
  and expired observations receive no extension.
* Raw detections, capture times and release decisions keep their original
  meaning. New desk PAN logs select the corrected clock with `pause2`.
  Replay keeps the original clock for `pause1` logs. The requested motor
  speed, output, stride, acceleration, joint limits and return stay fixed.

The 45% allowance is an empirical estimate. We do not know the shutter
time of each physical frame. An earlier pilot that shifted the detected
pixel itself degraded agreement with the visible silhouette. A local
search seeded by small detections sometimes followed stationary orange
clutter, so we excluded those seeds. On 11 private archived table stills,
three consecutive reads per image gave identical marks to the previous
detector. The six historical drops have numeric tracks only. The new
image search cannot be scored on those lost exposures.

## What the simulator sees

[Exposure](../../../scripts/bouncing/exposure_score.py) samples the
existing finite moving blade, drive and flight model at 300 Hz. It
integrates the orange silhouettes over 65–99% of a 20 or 30 FPS period.
The table camera has its own shutter phase, dropped observations,
contrast, gain, tint, noise and abrupt lighting changes. It renders a
translated red ellipse and fits the blade from three pre-drop images.
Failures stay in the denominator. The public table observation is
replaced with the image detector output before processing. A missing
detection remains missing. The measured blade reference replaces the
original fixture's starting estimate for local reconstruction.

The wrist uses independent noisy numeric sightings with dropout and a
moving average over the exposure for confirmation. The processing
budgets are 9 ms table and 1 ms wrist from [Desk 09](../desk09/README.md).
This isolates the shutter. It assumes a stable table viewpoint and
does not render fingers, rolling shutter, arbitrary color changes,
the full arm or wrist optics. After the evaluation flight the shared
recovery fixture sends absent ball marks. The stored local camera
background is one still. All new balls and blades are simulated.

## Selection and confirmation

In development on 72 desk-background draws the wrist used instantaneous
sightings. Repeats with settled return were 10 with Desk 13, 11 with
local search, 16 with search and 45% timing compensation, and 15 with a
full period. We kept 45% for two fresh 48-drop panels with wrist blur.
The second changes the grip, load, play geometry and drive profiles.
Each role starts from the same table experience and accumulates its own
history. A repeat requires two active rises of at least 45 mm with
upward blade speed over 10 mm/s and settled recovery within 1.5°.

| Saved desk background, 96 draws | Desk 13 | Local search | Search and clock |
|---|---:|---:|---:|
| Blade acquired | 90 | 90 | 90 |
| Held frames within half a radius | 1058/1074 | 1066/1074 | 1066/1074 |
| Falling frames within half a radius | 400/444 | 410/444 | 409/443 |
| Wrong / absent on visible falling frames | 24 / 20 | 18 / 16 | 18 / 16 |
| Release detected | 75 | 75 | 75 |
| Premature | 0 | 0 | 0 |
| Median detection after release | 133 ms | 133 ms | 133 ms |
| First hit moving up | 39 | 37 | 44 |
| Active rises in 120–200 mm band | 19 | 20 | 30 |
| Three assisted rises | 1 | 1 | 2 |
| Settled returns | 72 | 72 | 72 |
| Edge endings | 64 | 66 | 67 |
| Repeats with return, regular | 2 | 4 | 9 |
| Repeats with return, changed | 8 | 9 | 9 |
| Repeats with return, total | 10 | 13 | 18 |

The new clock changed contact time, so one fewer exposure preceded
first impact. Against Desk 13 there were 12 gained repeats and four
lost. Seven of the eight net gains came on regular draws. Against
local search alone there were seven gains and two losses. On the first
two attempts after profile switches, repeats with recovery rose from
five to 12 of 44. Edge losses increased. The drop detector still missed
15 releases after six acquisition failures.

At 20 FPS the combined policy detected 24/36 drops and repeated with
return on 3/36. At 30 FPS it detected 51/60 and repeated on 15/60.
Drive and lighting profiles differ between these groups, so the
difference cannot be attributed to frame rate alone.

Seven negative scenarios used the same 16 desk draws each. They covered
a held ball, no ball, slow lowering, simulated image shift, oscillating
hand motion, tremor and disappearance. Two blade acquisitions failed
per scenario. Neither detector started on the remaining 98 sequences.

## Does online learning account for the gain?

On a separate rendered synthetic background, 24 regular and 12 changed
draws produced the following repeats with return. These small controls
compare the entire policy, including its past feedback.

| Policy | Regular | Changed | Total |
|---|---:|---:|---:|
| Desk 13 | 3 | 1 | 4 |
| Local search | 4 | 1 | 5 |
| Search and clock with continual learning | 5 | 2 | 7 |
| Restart from table fit each drop | 6 | 3 | 9 |
| Frozen table inverse | 6 | 3 | 9 |
| Rotated action labels | 6 | 3 | 9 |
| Original CL694 motor | 0 | 0 | 0 |
| Cold inverse | 0 | 0 | 0 |
| Passive hold | 0 | 0 | 0 |

The continual motor differed from the frozen target trace on 27/36
draws, including 18 by first contact. It gained one repeat and lost
three. The table fit helps here. The advantage of learned joint credit
remains unresolved. Differences include carried history, pitch feedback
and later visual divergence.

As a check on shorter exposures, compare just the clock on fresh numeric
sightings with no blur. General repeats slipped from 68 to 67 of 192
(12 gained, 13 lost), while slow drives improved from 55 to 59 of 160
(11 gained, seven lost). The result depends on how the camera is modeled.
Next investigate the missing release evidence at 20 FPS and why carrying
new motor fits can displace good first commands.

## Reproduction

Use the sibling Sandbox fake fixture, project Python environment and
one BLAS thread. These commands write only numeric diagnostics.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m scripts.bouncing.exposure_score controls --first 105700 --count 1 --transfer --out runs/desk/controls105700.json
python -m scripts.bouncing.exposure_score controls --first 105800 --count 2 --out runs/desk/controls105800.json
python -m scripts.bouncing.exposure_score numeric --first 106000 --count 8 --out runs/desk/numeric106000.json
python -m scripts.bouncing.exposure_score numeric --first 106100 --count 8 --transfer --out runs/desk/numeric106100.json
python -m scripts.bouncing.exposure_score slow --first 106200 --count 40 --out runs/desk/numeric106200.json
python -m scripts.bouncing.exposure_score slow --first 106300 --count 40 --transfer --out runs/desk/numeric106300.json
python -m pytest -q tests/test_bounce_exposure.py tests/test_bounce_desk.py
```

For the private panels pass `--background` with the tenth held RGB pair
in filename order. Use `phase` at 105200 and 105300 with count 3,
`confirm` at 105500 and 105600 with count 4 and `--transfer` on the
second of each pair. Use `negatives` at 105400 with count 16. Omitting
the image generates a synthetic scene with different scores.
