# Desk 39 · Earlier release cues and sudden tracking jumps

**Offline only.** The largest improvement was rejecting a false
descent when tracking switched objects. On 400 new simulated holds
with one lower distractor, false starts fell from 354 to 46. In
312 rendered drops with matched camera timing, the paddle rose at
first contact on 166 attempts versus 161 for [Desk 38](../desk38/README.md).
Two assisted hits with a settled return rose from 110 to 112. A timing
stress test erased this small repeat advantage. Neither test establishes
reliable physical bouncing.

## What changed in Ready

The [release detector](../../../scripts/continual/bounce_edge.py) keeps
the steady hold, registered table view and [hand separation check](../desk36/README.md).
It gets two additional tests from ordinary observations.

* **A sudden jump from rest.** In the first 75 ms after a stable sighting,
  check whether the apparent descent exceeds both 2.3 radii and an
  allowance for localization and motion. The allowance is one ball
  radius plus 0.25 m/s initial speed and 16 m/s² acceleration over the
  elapsed time, using the existing 20 mm radius scale. Ignore that mark
  if its size is outside 78–128% of the held radius, the wrist mark is
  missing or the wrist mark remains near its held position. Treat the
  table observation as missing, without synthesizing a position. This
  does not override an ongoing separation check or suppress a later
  flight. A long camera gap, persistent clutter, a throw or different
  gravity could defeat this heuristic.
* **A second way to recognize descent.** On a direct table feed, compare
  a 17 × 64 patch below the held center to the latest frame. Project
  color onto the direction from the local background to the ball for
  each exposure. This also works when the two have similar luminance.
  Measure the shift of the midpoint and the increase in width between
  15% and 85% foreground coverage. Require a stable blade, a recent
  downward step between 0.25 and 0.9 radii from the hold, at least
  0.20 radii of edge motion, agreement with the measured displacement
  within 0.24 radii and at least 0.14 radii of broadening. Reject
  insufficient contrast, inconsistent colors, clipped patches and
  evidence of a descending hand. Require either an upward shift of the
  strip above the ball or an exceptionally close stationary match.
  Stationary background can also give that match. The test cannot
  certify that a person's fingers are clear.

The second test supplements the normal trigger when the current Ready
session has zero pitch weight. This is the starting value, or at most
0.65° of signed early travel on the last informative drop. A reversal
can also produce zero weight on a responsive drive. The previous
controller retains its usual release rule on stronger readings, with
the jump check still active. Early cues use the current measured table
mark. No command is backdated. The CL694 motor, continual updates,
checkpoint, joint limits and camera exposure settings are unchanged.
No hidden physics, simulation events, backpropagation, additional
movement or user calibration enter the detector.

Ready temporarily retains a reference to the unannotated native table
image in its existing 12-frame buffer. The shared JPEG path retains
the previous visual cues and gains the jump check. The UI can display
**Blur cue** after a drop. Logs save the scalar comparisons under
`onset.edge1`, eligibility under `onset.edge_enabled` and skipped
timestamps in `onset.ignored_jumps`. Replay checks the geometry, timing,
release context and issued commands without pixels. Four archived
physical attempts replayed with 40, 136, 24 and 51 exchanges verified.
Those recordings cannot test the new image measurement.

## Why reject jumps?

In a rendered camera-turn test over a local room image the tracker
switched from a stationary 22 px radius ball to a 15 px radius orange
object 132 px lower in about 47 ms. The wrist stayed still. Desk 38
started **13 ms before release**. On the identical control case with
the new filter, the cue came **107 ms after release**. On the whole
32-drop regression panel both controllers scored 15 repeat returns.
Triples went from four to three. This panel informed development and
is excluded from the totals below.

[Numeric replay](../../../scripts/bouncing/front_audit.py) tests
asynchronous 20 and 30 Hz views, random gaps and noisy marks. Replace
one table mark about 160 ms before the possible drop with a distractor
2.8–7.2 radii lower and 66–110% of the original radius. Wrist observations
are unchanged. Each row below reuses 400 fresh seeds with local idle
read durations. The first trials on 240 other seeds motivated the
time-dependent threshold. A fixed 3.5-radius cutoff with a size change
or stationary wrist left 62 of 207 false starts there.

| Scenario | Prior early | New early | Prior after release | New after release |
|---|---:|---:|---:|---:|
| Steady hold | 0 | 0 | — | — |
| Hold with distractor | 354 | 46 | — | — |
| Distractor then actual drop | 354 | 46 | 43 | 338 |
| Drop alone | 0 | 0 | 393 | 393 |

All 393 shared clean starts kept their timing. On the distractor then
drop test, 16 new attempts never triggered. Remaining early starts can
include a jump below the threshold or one after a long gap. On nine
selected physical mark windows with 32 timing draws each, **no decision
changed**. As in [Desk 13](../desk13/README.md), only two of the six
drop-like windows triggered. The archived marks lack images. Missing
camera evidence remains a problem.

## Selection and hand controls

A grayscale lower edge often lacked contrast. One early color pilot
lost its frame reference after the first placement. That pilot and an
earlier comparison with a shared response bank are excluded. Regression
tests check that later color frames reach the detector and that each
controller receives its own previous response.

On 80 development drops with slow wrist motion, allowing blur without
positive hand evidence increased first upward hits from 33 to 40.
Fast carried motion could also produce a streak. Requiring a retreat or
high stationary match reduced sensitivity. The later combined rule
increased first upward hits from 44 to 51 on 96 wrist draws and
repeat returns from 28 to 30. On 96 broad draws it tied at 36 repeats
and on 96 camera-turn draws it fell from 30 to 28. The losses on that
last panel occurred after positive pitch response, motivating the gate.
On 144 new broad draws the gate improved repeats from 76 to 78 but
lost one triple. On the original camera-turn panel it restored the
two lost repeats. These development draws are excluded below.

On 112 development seeds with generated fingers or hand cutouts from
four local stills, the selected early test without the jump filter
added no triggers across 1,008 negative motions. The previous rule
already triggered on 175 of 672 fast lowerings and one of 112 slow
lowerings. On 112 releases with upward hand withdrawal, detection rose
from 111 to 112 and 12 shared detections came earlier.

A further 48 seeds with both changes gave **70 false starts out of 288
quick lowerings** for both controllers. Neither fired on 144 stationary,
slow or tremor cases. All 48 withdrawal drops started, seven earlier.
Both detected 48/48 with a stationary hand, 42/48 with a briefly
following hand and 48/48 without a hand. These tests render hand and ball
motion over the same shutter interval with synthetic wrist marks.
They reuse seeds across motions. Release the ball from still.

## Closed loop

The [matched simulator](../../../scripts/bouncing/front_score.py) renders
both views. It retains input latency, shutter blur, light changes,
camera loss, approximate finger motion, loaded offsets and the finite
moving blade. Half the draws change the mounting and leverage. The
clutter panel uses an earlier private room still, which already contains
the arm and a ball, with a simulated camera turn during flight.
A repeat needs at least two active hits above 10 mm/s with subsequent
rise of at least 45 mm and a settled return. Triples require three.
Intervening passive hits are allowed. The simulator alone scores contact.

| Panel | Attempts | Triggered | First hit up, old → new | Repeat returns | Triple returns |
|---|---:|---:|---:|---:|---:|
| Broad drives | 120 | 113 | 76 → 76 | 47 → 47 | 13 → 13 |
| Clutter and camera turn | 72 | 53 | 34 → 36 | 25 → 26 | 7 → 7 |
| Wrist models from Desk 38 | 48 | 44 | 20 → 21 | 16 → 16 | 3 → 3 |
| Varied delay and height, equal timing | 72 | 55 | 31 → 33 | 22 → 23 | 8 → 9 |
| Total | 312 | 265 | 161 → 166 | 110 → 112 | 31 → 32 |

Both acquired 312 blades, settled on 263 attempts and fired early on
none. The new cue advanced ten starts by 24–57 ms, median 34 ms.
There were two repeat gains and no displaced wins, leaving one gain
after dropping the strongest group. Assisted hits rose from 345 to 353.
Repeats in the first two drops per drive rose from 59 to 61, and on
transfer from 59 to 60. Groups share learning history.

On the wrist panel, the online motor and rotated joint labels each
scored 16 repeats. Frozen and per-drop fresh scored 15 each. Cold,
original reset and hold scored zero. This supports a useful acquired
motor but gives no clear evidence for learning the right joint
association. The passive score requires active assistance by definition.

**Timing sensitivity.** The first three panels scored 89 repeats
versus 88. On the fourth panel, adding 1 ms to the candidate's table
processing on every frame reduced its 23 repeats to 20 against the
same 22 prior wins. That yields 109 versus 110 overall, two gains and
three displaced wins. This stress run came before the equal-time rerun.
Prior rows matched exactly. The jump-only arm at the same extra cost
scored 19. The simulation rounds the control schedule to 300 Hz ticks.

Actual patch processing happens after the snapshot on the motor thread.
A local single-threaded benchmark of 400 sequences using the textured
test fixture measured median/p95 observation times of 0.37/0.55 ms on
a held frame and 0.75/1.02 ms on the early frame versus 0.23/0.36 ms
and 0.08/0.12 ms before. The older detector did not fire there.
This excludes capture, registration, learning and bus time. Neither
simulation establishes the physical write delay.

## Reproduce

[Scores](scores.csv) lists aggregate results per seed block and role.
Use one run per distinct first seed. Set `--synthetic` when recorded
clock is false, use the transfer and reverse flags as shown, and pass
the eighth sorted held still as `--background` for the local clutter
panels. The 190500 block is the regression only. Use synthetic timing
and omit local background for an independent experiment without the
private files. The simple numeric audit also works without a folder.

```powershell
python -m scripts.bouncing.front_audit --first 193200 --count 400 --folder runs/ready
python -m scripts.bouncing.front_score guard --first 192400 --count 5 --fps 20 --reverse --out runs/desk/frontguard192400.json
python -m scripts.bouncing.front_score equal --first 194000 --count 3 --fps 20 --synthetic --out runs/desk/frontequal194000.json
python -m scripts.bouncing.unwind_audit runs/desk/frontguard192400.json
python -m scripts.bouncing.carry_audit fast ease lurch plunge dash brake hold slow tremor fall open follow alone --front relative --first 194400 --count 24
```

Run the last command again with `--first 194500 --folder runs/visibility/held`
for the local hand cutouts. In the CSV, `prior` is Desk 38, `relative`
is the response-gated detector, `always` allows the cue at every pitch
weight and `filtered` only rejects jumps. `early` counts repeat returns
in the first two attempts per drive, `early_starts` counts triggers before
release and `changed` counts repeat returns on transfer.
