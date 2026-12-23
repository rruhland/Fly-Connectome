# Desk 13 · Can we see release early enough to lift?

[Desk 12](../desk12/README.md) attributed most missed upward first
contacts on the general panel to late detection relative to drive lag.
Here we change when Ready recognizes release and which completed frames
it uses. We keep the [CL694](../../cl694_encounter_repeat/README.md)
22-stroke table prior, [Desk 11](../desk11/README.md) motor learning,
direct joint commands, return policy and actuator settings. All tests
were offline. No arm or camera was opened.

## Ready behavior

[Pause](../../../scripts/continual/bounce_onset.py) learns a reference
while the user holds the ball over the blade. Within a 300 ms window it
needs at least three table sightings spanning 180 ms near the median
position. It allows one outlier, requires the newest sighting to be
steady and uses the existing drop-zone check, a visible blade reference
and at least two plausible paired wrist marks. A wrist frame may be
reused. **Drop now** indicates a recent reference. It expires after
215 ms without confirmation. The next attempt acquires a new one.

The table must show a downward step relative to a stable blade. A move
of over 0.70 ball radii with sustained speed above 0.23 m/s can trigger
on its own. With wrist confirmation above 0.32 wrist radii, the table
can trigger above 0.30 radii and 0.195 m/s. The additional step, scale,
time and alignment checks are in the source. Only the table supplies
the height for control. Both cameras are sampled from the latest
completed observations at encoder readback, including after good joint
response. A wrist mark can be less than 65 ms older or up to 50 ms
newer than its table frame. The loop never waits for a camera.
`pause1` logs wrist capture and processing times alongside each pair.
Replay checks their availability and preserves earlier log behavior.

## Camera evidence

Nine selected local windows have numeric marks but lack processing
timestamps. Replay uses the previous wrist sighting only and assumes
a 90 px blade radius around the local median center. The offsets below
are from selected table frames. True release times are unknown.

| Saved window | Old | Ready | Experimental bridge |
|---|---:|---:|---:|
| observed 737 | +48 ms | +48 ms | +48 ms |
| observed 1136 | missed | +48 ms | +48 ms |
| fall 807 | missed | missed | missed |
| fall 868 | missed | missed | +64 ms |
| litmarks 3078 | missed | missed | missed |
| litmarks 3134 | +32 ms | missed | missed |
| Three carried ball controls | idle | idle | idle |

Both detectors found **2 of 6** drop-like windows. The new rule lost a
short, unsteady hold. Neither recovered the blank frames in fall 807.
The bridge estimated a missing table height from the wrist in fall 868
but triggered on slow carried motion in the stress test. It stays
offline. These selected examples cannot estimate a live success rate.

### Controlled negatives

Each scenario uses 240 two-second draws at 20 or 30 FPS, independent
camera phase and jitter, 8.5% random losses, a 28 ms delay and 9/1 ms
table/wrist processing budgets. All detectors read at 30 Hz. These
trials inject noise into numeric sights after registration. The shake
case tests a residual 10 px common shift of the table ball and blade.

| Scenario | Old starts | Ready starts |
|---|---:|---:|
| Empty | 0 | 0 |
| Still ball | 0 | 0 |
| 3 mm tremor | 1 | 0 |
| Camera shake | 57 | 0 |
| One 9 px jump | 39 | 0 |
| Lowered at 90 mm/s | 6 | 0 |
| Oscillating hand | 229 | 0 |
| Actual simulated fall | 237 | 237 |

Both had zero premature starts on falls and a 133 ms median release
delay. Across 1,680 negative draws, the shorter paired detector made
five false starts and the bridge made 21. The selected rule made zero.
The oscillation accounts for most old errors. These counts depend on
the chosen motions and do not rule out other false triggers.

### Pixel tests

Each of four conditions has eight drops and eight held controls per
background. The renderer integrates the moving ball over 31 ms at
30 FPS or 46–48 ms at 20 FPS, including dim and abrupt lighting
changes. It uses independent phases and geometry for the two views,
a shared release clock, ten held frames after blade acquisition and an
18 ms transport delay plus processing. Only cues before first impact
count. This tests appearance and sampling without calibrated stereo.

Both rules acquired the blade and detected 32/32 falls on synthetic
backgrounds. Median dim detection moved from 116.5 to 100 ms. With
a private desk photograph as the table background both acquired
28/32 blades and detected 26/32 drops. Neither fired early or on
acquired holds. The paddle and ball were rendered in both panels.
The four acquisition failures precede release logic.

## Matched simulated strikes

Each role gets independent learner state and the same sequence of
draws. The control loop sees only public sensor feedback and its own
commands. No backpropagation or simulator labels enter the learner.
Each column pairs regular and changed mounting, load, clearance and
flight draws from the existing profile families. The separate slow
panel stresses partial and wrist-dominated motion. A repeat with return
requires two active contacts each producing at least 45 mm rise with
upward surface speed above 10 mm/s, followed by settled recovery.

| Controller | General / 192 | Slow / 160 |
|---|---:|---:|
| Desk 11 Ready | 55 | 47 |
| Old detector, refresh every read | 60 | 49 |
| **Ready with confirmed pause** | **57** | **48** |
| Experimental wrist bridge | 59 | 48 |
| Rotated action labels | 61 | 47 |
| Restart from table fit each drop | 54 | 23 |
| Frozen table inverse | 55 | 24 |
| Cold inverse | 1 | 0 |
| Original CL694 motor | 2 | 0 |
| Passive hold | 0 | 0 |

The first two rows use the old optics. All controls below the bridge
use the new optics. Refresh alone scored higher on repeat with return
but retains the old false starts on the shared detector clock. The
rotated control still challenges any claim that correct joint credit
explains the gain. A table prior and persistent state look useful on
slow drives. The causal contribution of the inverse fit remains open.

| Measure | General old → Ready | Slow old → Ready |
|---|---:|---:|
| Release detected | 192 → 190 | 158 → 157 |
| First hit missed upward motion with too little time for lag | 61 → 54 | 41 → 40 |
| Median command lead at first hit | 70 → 77 ms | 87 → 90 ms |
| First contact moving up | 111 → 114 | 77 → 79 |
| Active second contact moving up | 94 → 99 | 122 → 124 |
| Assisted rises of 120–200 mm | 87 → 89 | 32 → 35 |
| Drops with three or more assisted rises | 6 → 9 | 6 → 8 |
| Edge endings | 145 → 149 | 102 → 102 |
| Settled returns | 187 → 184 | 148 → 147 |
| Changed panel repeats with return | 33 → 33 | 18 → 18 |

Lead measures the first target more than 0.15° from home on drops
with a target and contact. Late misses compare activation plus 10 ms
and the simulated drive delay against first impact. No detector
triggered before release on these panels. Relative to Desk 11, Ready
gained 11 and lost nine repeats on general draws, gained five and lost
four on slow draws. Net changes are small. Returns and general edge
endings worsened. Changed-panel repeat totals tied.

Starting both policies from a read-only private checkpoint with 2,635
completed pairs changed general repeats with return from 54 to 60 and
slow repeats from 48 to 50. This reuses the same draws. There is no
independent physical validation. The next bottlenecks are visibility
during fast descent and lateral loss off the blade.

## Reproduce offline

From the repository root with the sibling Sandbox fake bus available,
use the project Python environment and one BLAS thread. Each confirm
command runs all ten roles. Sum `summary[role].repeat_return` across
the corresponding two files. The selected detector is `relative` in
confirm and `firm` in stress and pixels.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m scripts.bouncing.onset_score stress --first 103700 --count 240 --out runs/desk/stress13.json
python -m scripts.bouncing.onset_score pixels --first 103600 --count 8 --out runs/desk/pixels13.json
python -m scripts.bouncing.onset_score confirm --first 104000 --count 8 --out runs/desk/general13.json
python -m scripts.bouncing.onset_score confirm --first 104100 --count 8 --transfer --out runs/desk/changed13.json
python -m scripts.bouncing.onset_score confirm --first 104200 --count 40 --slow --out runs/desk/slow13.json
python -m scripts.bouncing.onset_score confirm --first 104300 --count 40 --slow --transfer --out runs/desk/slowChanged13.json
python -m pytest -q tests/test_bounce_onset.py tests/test_bounce_desk.py
```

Optional `pixels --background` takes a local two-view RGB NumPy array.
`archive --out runs/desk/camera13.json` needs the original local
`runs/ready` tracks. Private images, marks and learner state stay local.
