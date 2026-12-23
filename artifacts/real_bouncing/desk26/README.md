# Desk 26 · Recognize a different ball during the drop hold

Ready can now select a white, bright green, blue or violet ball during
the usual pause above the paddle. The operator can change colors between
attempts. Orange retains priority. No new setting, reference height,
motor command or training target was introduced.

**Offline evidence only.** The simulated drops below used rendered balls,
simulated joints and a mix of synthetic and saved room backgrounds.
The arm and cameras remained disconnected from these tests.

## How selection works

[Palette](../../../scripts/continual/bounce_palette.py) finds compact
bright neutral or saturated objects at half resolution. It checks
ellipse fit, size and elongation and uses the short axis during vertical
blur. [DeskFrames](../../../scripts/bouncing/desk.py) registers table
measurements with the [Desk 25](../desk25/README.md) transform. Only
completed wrist frames within the normal timestamp window are eligible.

Before a hold, look for one plausible pair near the table drop axis.
The appearances must be both neutral or within 13 OpenCV hue units.
Keep a separate location, hue and radius for each camera. Reject
ambiguous matches. A plausible orange observation or an established
hold takes priority over acquiring a new pair. A pair missing for over
360 ms before release expires. A new attempt starts a fresh search.

The normal pause detector still decides when to display **Drop now**.
For alternate colors a table descent over 0.28 radii needs a wrist
descent of at least 0.18 wrist radii. Once play begins, either camera
can lose a mark independently. The existing wrist fallback, motor
learner, recovery and arming logic are unchanged. The player never
sees rendered centers, reference colors, scoring outcomes or drive
parameters. Replay uses the selected numerical marks. Older logs with
only orange marks cannot measure alternate color detection.

## Closed loop

The [experiment](../../../scripts/bouncing/palette_score.py) renders
both exposures, including the wrist streak from the shutter history.
It varies gain, tint, blur, dropped frames, timing, body response and
contact physics. Each group cycles ball colors. The saved-room panel
uses one archived table image with desk clutter and a synthetic wrist
background. It uses recorded camera clocks. Each role has its own motor
history. The orange-only and automatic trackers get equal processing
time here. Extra processing time is tested separately.

Count a first upward contact above 10 mm/s. A repeat with recovery
requires two assisted rises of at least 45 mm with upward surface
speed above 10 mm/s and a settled return. The last column counts
three or more assisted rises independent of return. All draws remain
in the denominator, including missing paddle references.

| Saved room, 96 draws each | Triggered | First up | Returned | Repeat with recovery | Three assisted |
|---|---:|---:|---:|---:|---:|
| Orange-only vision, continuing motor | 0 | 0 | 0 | 0 | 0 |
| Auto, continuing motor | 69 | 39 | 67 | 28 | 4 |
| Auto, frozen inverse | 69 | 39 | 67 | 29 | 3 |
| Auto, cold inverse | 69 | 2 | 67 | 1 | 0 |
| Auto, CL694 reset | 69 | 2 | 45 | 1 | 0 |
| Auto, passive | 69 | 0 | 67 | 0 | 0 |

Of 96 draws, 89 acquired the paddle, 86 selected a pair and 69
activated. The median activation was 123 ms after release. The
continuing motor gained 28 repeats and displaced zero, retaining
25 gains after excluding the strongest drive group. Fifteen repeats
came in the first two attempts per group and 15 on changed drives.
Both the frozen and continuing inverses scored 86 assisted rises.
The improvement comes from seeing a new set of balls. This comparison
does not establish an advantage from updating the inverse online.

| 24 draws per cell | Synthetic triggered / repeat with recovery | Saved room triggered / repeat with recovery |
|---|---:|---:|
| Blue | 23 / 10 | 17 / 7 |
| Green | 21 / 7 | 18 / 5 |
| Violet | 22 / 7 | 16 / 6 |
| White | 22 / 7 | 18 / 10 |

The synthetic pilot gained 31 repeats and displaced zero, with 14 in
the first two attempts per group and 17 on changed drives. In a
separate 96-draw saved-room panel with a camera turn beginning 235 ms
after release, 73 activated, 47 were moving up at first contact, 71
returned and 33 repeated with recovery. Seeds vary across panels.

## Timing and controls

On 22 saved images processed 12 times each, extra candidate extraction
alone took 0.657 / 0.819 / 1.017 ms at p50 / p95 / p99. This excludes
camera transport, registration and display. The live workers skip
extra masks in standby and after an orange lock. The simulation charges
1 ms of wrist processing to all roles and tests another 2 ms on each
camera for the delayed role.

| Panel | Triggered | First up | Returned | Repeat with recovery | Three assisted |
|---|---:|---:|---:|---:|---:|
| Orange, 72, original | 69 | 53 | 68 | 26 | 1 |
| Orange, 72, automatic | 69 | 53 | 68 | 26 | 1 |
| Orange, 72, automatic +2 ms | 69 | 54 | 68 | 26 | 3 |
| Other colors, synthetic clocks, 96 | 81 | 51 | 78 | 33 | 3 |
| Other colors, synthetic clocks, 96, +2 ms | 80 | 51 | 77 | 29 | 5 |

All 72 orange command traces matched at equal processing time.
The added delay gained three orange repeats and displaced three.
Small delays can change individual outcomes even at the same total.

The [pixel audit](../../../scripts/bouncing/palette_audit.py) also
tests a second fixture using saved images for **both** backgrounds.
Each case has 24 synthetic and 24 photo draws at 20 or 30 FPS. It
uses 7 ms table and 2 ms wrist processing and an approximate free-fall
contact deadline. It omits USB delay and motor control.

* No false release occurred in 384 negative draws. Of those, 376
  acquired the paddle. Cases included empty views, a ball in the table
  view only, mismatched colors, motion in one view only, lowering at
  90 mm/s, turning the table camera and a stationary hold.
* Ordinary falls triggered before estimated impact in 21/24 synthetic
  and 16/24 photo draws. Partial occlusion at the top of the ball
  reduced those to 20/24 and 15/24.
* A separate fake Ready session switched from green to white, replayed
  both attempts and checked recovery, checkpointing and absence of
  pre-release writes.

The photos come from a single room. A matching reflection, a hidden
wrist view, untested hues, low contrast or a different ball size can
still defeat the detector. The lower guide relies on orange marks.
[Earlier slow hand movement](../desk15/README.md) can still cause
false starts. Repeated real bounces and real alternate colors remain
unverified.

## Reproduction

Use the project Python environment. Private photos and local clock
logs stay outside git. The synthetic audit and the cost study can run
without them.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$cases = 'fall','finger','turn','hold','empty','alone','different','glare','wrist','lower'
python -m scripts.bouncing.palette_audit @cases --first 142200 --count 24
$photo = @(Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)[9].FullName
python -m scripts.bouncing.palette_audit @cases latency --first 142300 --count 24 --background $photo
python -m scripts.bouncing.palette_score pair --first 141000 --count 4 --fps 20 --out runs/desk/palette141000.json
```

For each study use four panels. Add 0, 100, 200 and 300 to the first
seed. Pass 20 FPS for the first two, 30 FPS for the last two and
`--transfer` for the second and fourth. Use the resulting seed in each
output filename.

| Study | First seed | Count per drive | Extra flags |
|---|---:|---:|---|
| pair | 141000 | 4 | |
| check | 141400 | 4 | `--reverse --background $photo` |
| orange | 141800 | 3 | `--reverse` |
| cost | 142500 | 4 | `--synthetic` |
| turn | 143000 | 4 | `--background $photo` |

```powershell
$paths = 141000,141100,141200,141300 | ForEach-Object { "runs/desk/palette$_.json" }
python -m scripts.bouncing.headroom_audit @paths
python -m pytest -q tests/test_bounce_palette.py tests/test_bounce_latency.py tests/test_bounce_desk.py
```
