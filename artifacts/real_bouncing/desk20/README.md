# Desk 20 · Keep the ball in view across short gaps

On 72 low-FPS rendered attempts from [Desk 19](../desk19/README.md)
Ready acquired 68 blades, detected 55 releases and lifted into 34 first
contacts. Only six trials achieved two assisted rises with recovery.
Some strong first hits lost the camera stream before the next contact.
We kept the release rule and tested what happens after it fires.

## What now runs in Ready

[Relay](../../../scripts/continual/bounce_relay.py) starts fresh on
each attempt. It uses the existing steady ball and blade reference
and the paired wrist observation timestamps. A wrist image cannot
start movement or supply the release height. A missing table detection
stays missing in the measured track. The fallback is used only when
the regular optical clock can no longer supply a position.

1. Convert vertical wrist displacement from the held reference using
   the 20 mm ball radius. Estimate the blade's change in height from
   the registered table image. Horizontal position stays unchanged.
2. Fit a scale through the origin between wrist displacement and
   measured table descent relative to the blade. One 40 mm observation
   at unit scale regularizes the fit. Require a new paired wrist mark
   within 20 ms, over 35 mm of apparent descent and a plausible ratio.
   Clamp the fitted slope to 0.65–1.65. No physical calibration file or
   simulated contact label enters the fit.
3. On a blank table observation, require a visible blade, a plausible
   wrist mark newer than the last table position and bounded relative
   motion. The wrist mark can be at most 55 ms earlier or 36 ms later
   than that frame. The existing snapshot still requires both results
   complete at readout. Use the corrected wrist height only while the
   wrist mark is under 68 ms old and the last valid table position is
   under 175 ms old. Never insert it into the table fit or treat it as
   evidence of a physical bounce.

The ordinary table clock retains its 90 ms horizon. Reacquisition
takes priority. The original motor expiry still applies when neither
stream supplies a position. Direct joint control, motor fitting,
limits, arming and return are unchanged. The height fit is local to
this attempt because the grip and camera angles can change. The
motor learner retains its existing checkpoint behavior.

New records include `wrist_relay` with profile `relay1` and the
feedback and camera timestamps for each fallback read used in a
logged exchange. Replay recomputes the decisions and checks those
times. The fake Sandbox test masks table observations on two
successive drops and verifies return, learning, replay and rejection
of altered wrist times. The four older physical logs replayed across
251 exchanges and 186 verified marks. No live device was opened.

## Closed-loop results

Use the [Desk 19](../desk19/README.md) timing rule in every role.
The [evaluator](../../../scripts/bouncing/relay_score.py) uses the
same initial read phase, camera clocks, drive and contact draws across
roles. Each has its own motor history. An assisted rise requires
active control, upward blade speed over 10 mm/s and at least 45 mm of
rise. A repeat with recovery needs two such rises and settling within
1.5° of home. A second contact while active does not guarantee lift.

| Rendered trials | Draws | Acquired | Activated | Active at second, old → new | Repeats with return, old → new | Frozen with relay | Flat with relay |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recorded clocks, 20 FPS | 90 | 88 | 72 | 28 → 47 | 7 → 11 | 9 | 12 |
| Recorded clocks, 30 FPS | 90 | 81 | 72 | 56 → 57 | 24 → 26 | 22 | 25 |
| Wrist stress, recorded 20 FPS | 63 | 60 | 46 | 16 → 21 | 5 → 8 | 8 | 8 |
| Wrist stress, synthetic clocks | 91 | 91 | 81 | 58 → 61 | 31 → 32 | 33 | 33 |

On the 180 regular trials there were seven gained repeats and one lost.
Both policies saw 127 second contacts on detected drops. The controller
was still active for 104 vs 84. Settled returns fell from 142 to 141,
edge exits rose from 135 to 136, and both produced five triples.
Repeats in the first two attempts after drive changes rose from four
to six. The 20 FPS group still missed 18 releases, and 32 first
commands were already late for the simulated drive. FPS groups use
different drives. These are rendered tests on a local room image with
independent projected wrist marks averaged over the shutter. They
cannot establish physical performance.

The 154 stress draws added changes in wrist scale and apparent ball
radius, motion-dependent losses, occasional glare marks, extra pixel
noise and a view shift up to 50 pixels per axis during play. The
synthetic runs use jittered clocks and generated backgrounds.
Scheduled relay gained four repeats and lost none against Desk 19.
Frozen and flat each edged out the updating relay by one. A shifted
camera can still produce an incorrect estimate or a missing mark.

### What produced the gain?

The flat control requires the same plausible wrist evidence and then
uses the last table position. It tied at 37 regular repeats, exchanging
two wins in each direction. **Maintaining optical continuity accounts
for most of the measured benefit.** The fitted height was more accurate
on regular rendered trials. At 72 fallback reads during scored flight,
mean absolute error against current simulated height was 49 mm with
the learned scale, 61 mm with ball radius alone and 71 mm using the
last table height. All three estimates were compared on the same
trajectory. The other five reads occurred outside scored flight.
On 35 wrist-stress reads the errors were 58, 63 and 64 mm. On the nine
of those using synthetic clocks, flat won at 23 vs 62 mm. The wrist
estimate can be substantially wrong because of delay and motion.

| Numeric marks, 192 draws | Up first | Active second | Returned | Repeats with return | Regular / transfer repeats |
|---|---:|---:|---:|---:|---:|
| Desk 19 | 135 | 153 | 182 | 70 | 35 / 35 |
| Relay | 135 | 168 | 182 | 76 | 38 / 38 |
| Frozen motor | 134 | 169 | 182 | 74 | 37 / 37 |
| Fresh motor updates each drop | 134 | 169 | 182 | 74 | 37 / 37 |
| Rotated action labels | 137 | 166 | 182 | 80 | 40 / 40 |
| Flat with relay | 136 | 168 | 182 | 77 | 39 / 38 |
| Cold | 2 | 174 | 180 | 0 | 0 / 0 |
| CL694 reset | 19 | 165 | 133 | 5 | 3 / 2 |
| Passive | 0 | 0 | 182 | 0 | 0 / 0 |

The numeric comparison gained eight repeats and lost two against
Desk 19. First-two repeats after drive switches fell from 20 to 19.
All roles activated 186 times with zero premature starts. Every
fresh vs frozen target divergence occurred after first contact (88
draws). With persistent learning, 115 first differences preceded
contact and 60 followed it. Rotating the action labels across joints
actually gained four repeats over the correct association. This is
evidence against attributing the improvement to a more accurate learned
joint inverse. It warrants testing the effect of reducing or regularizing
carried corrections separately from learning new joint relationships.

### Private recordings

[Masked replay](../../../scripts/bouncing/relay_archive.py) hides one
table ball observation at a time. The estimator receives the wrist
and visible blade and predicts the omitted table height before fitting
that pair. It initializes short segments from high sightings. It does
not run the release detector or command the arm. These are noisy
image-based height proxies without ground truth, dominated by slow
movement. Availability assumes a wrist timestamp within −55 to +5 ms
of the table frame. Some records lack processing timestamps.

| Recording | Estimates / candidates | Mean absolute mm, fit | Radius only | Previous table |
|---|---:|---:|---:|---:|
| eye pair | 633 / 786 | 3.53 | 3.59 | 1.52 |
| observed | 100 / 137 | 5.24 | 6.36 | 5.67 |
| fall | 89 / 115 | 6.12 | 6.38 | 6.16 |
| litmarks | 4 / 11 | 2.49 | 2.49 | 5.78 |

Coverage is thin in the faster recording. Both cameras can lose the
ball together. Wrist recovery cannot help when the initial drop was
missed. The fit offers no general solution for arbitrary camera roll.

## Reproduction

Run in the project environment with the sibling Sandbox fixture.
The synthetic example needs no local camera data. The other studies
use private [Desk 18](../desk18/README.md) clock files. Rendered
recorded-clock runs take `--background` with the tenth RGB pair in
filename order under `runs/visibility/held`.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m pytest -q tests/test_bounce_relay.py tests/test_bounce_desk.py
python -m scripts.bouncing.relay_score render --synthetic --stress --first 122800 --fps 20 --count 7 --out runs/desk/relay122800.json
python -m scripts.bouncing.relay_score check --first 122400 --count 8 --out runs/desk/relay122400.json
python -m scripts.bouncing.relay_archive
```

Run each row twice, adding 100 to the first seed and `--transfer` on
the second run. Counts are per drive. The candidate is `relative`.
Pilot compared shorter expiry, unit scale and flat. The latest study
also read the wrist between table frames. That extra path achieved
14 repeats vs 15 with the paired fit on 72 low-FPS draws, and 25
each at 30 FPS on 75 draws. It remains offline.

| Study | First | Count | FPS | Extra options |
|---|---:|---:|---|---|
| pilot | 121200 | 7 | numeric | |
| pilot | 121400 | 8 | 20 | |
| latest | 121600 | 8 | 20 | --method latest --reverse |
| latest | 121800 | 5 | 30 | --method latest |
| render | 122000 | 10 | 20 | |
| render | 122200 | 7 | 20 | --stress --reverse |
| check | 122400 | 8 | numeric | |
| render | 122600 | 6 | 30 | --reverse |
| render | 122800 | 7 | 20, 30 | --stress --synthetic |
