# Desk 05 · When the table camera moves

**A modest downward camera shift could trigger the motor while the ball
was still held.** Ready now registers the table view to a background
image, independently of the arm. The correction is enabled on the desk
path. The preview, lift measurement and optional stereo survey still use
raw marks. This study did not move the physical arm or cameras.

## What changed

[Scene](../../../scripts/continual/bounce_scene.py) tracks corners in the
upper 60% of the image against a fixed reference. It fits translation,
in-plane rotation and uniform scale. It rejects poorly distributed matches
and tries independent ORB features if local optical flow fails. The same
inverse maps the measured ball center, apparent radius, blade center and
ellipse. The reference stays fixed to avoid integrating small errors.
The alignment uses neither a known turn nor an assumed ball path.

Missing matches temporarily supply no marks. After three failures the
next reference gets a different identifier. Ready discards the old
release cue and waits for a stable blade in the new view. If the arm had
already started a stroke, it requests hold and follows its normal return
path. When the upper view has too little texture, Ready checks the held
blade for a shift before accepting a release. A blade under motor control
cannot serve as a stationary background. Numeric table transforms and
corrected marks stay in local logs. Replay starts from those marks.

## Image experiment

Run `python -m scripts.bouncing.scene_score` for seeds 94800–94805.
Development used 94700–94701. Simulate shutter smear, compression and
four lighting and frame-rate conditions from [Desk 02](../desk02/README.md).
Apply the camera motion to the image. The detector receives only pixels,
with an available wrist sighting assumed. Each condition has 24 held
and 24 falling balls. A trigger before release is a failure even when
the ball later falls. Registration error uses known test points solely
for scoring.

| Motion | False starts on held balls, old / new | On-time detections, old / new | Registration p95 |
| --- | ---: | ---: | ---: |
| Still | 0 / 0 | 24 / 24 | 0 px |
| Down 20 px | 24 / 0 | 0 / 24 | 0.18 px |
| Shift 51 px right, 15 px up, rotate 4° | 0 / 0 | 0 / 24 | 0.73 px |
| Sweep 72 px left, 34 px down, rotate −5° | 0 / 0 | 0 / 24 | 0.81 px |

The uncorrected downward shift also caused 24 premature triggers in
the falling set. Registration took 8.75–9.42 ms at p95 across conditions
on this machine, excluding detection, capture, and motor processing.
A separate run used the upper 275 rows of a local table image in memory
as background with synthetic ball and paddle. For seeds 95000–95002
there were 48/48 on-time releases and 0/48 held triggers with correction.
The original detector triggered on all 12 held downward shifts. No
private imagery is in the repo. The physical camera remained stationary.
A pixel warp does not reproduce viewpoint-dependent parallax, rolling
shutter, a moving person or large depth changes.

## Closed loop

Run `python -m scripts.bouncing.scene_play` with the sibling fake Sandbox
fixture. Use 32 drops starting at seed 95100 across the four drive and
camera profiles from [Desk 03](../desk03/README.md). The table view
shifts by ±99 pixels horizontally and 16 vertically with ±5° roll over
100 ms around the first rebound. Estimate registration from rendered
backgrounds and apply it to delayed, noisy, sometimes missing marks.
This isolates the correction from pixel detection. Compare a stationary
camera, a moving camera without correction and the same movement with
correction, in that order. Carry keeps the inverse across all 32 drops
and three changes of body. No other role retains motor history across drops.

| Policy | Controller active at second contact | Two assisted rises | 12–20 cm rises |
| --- | ---: | ---: | ---: |
| Original CL694 | 26 / 7 / 26 | 1 / 0 / 1 | 5 / 5 / 5 |
| Desk online | 20 / 7 / 20 | 2 / 0 / 2 | 5 / 5 / 5 |
| Desk frozen | 20 / 7 / 20 | 2 / 0 / 2 | 5 / 5 / 5 |
| Desk cold | 26 / 6 / 26 | 0 / 0 / 0 | 3 / 3 / 3 |
| Desk carry | 23 / 9 / 25 | 3 / 1 / 4 | 8 / 4 / 7 |
| Passive | 0 / 0 / 0 | 0 / 0 / 0 | 6 / 6 / 6 |

For carry, correction gained active second contact on 17 drops and
lost one. Optical expiry dropped from 28 to 12. The assisted pair count
gained on four and lost one. An assisted rise requires at least 45 mm,
an active controller and an upward surface speed above 1 cm/s. Passive
rises still count toward the height band. The online and frozen results
do not establish a benefit from updating the inverse on this test.
An additional two-drop fake-bus test interrupts an active controller
with a new reference, verifies recovery to the original joint targets,
reloads motor statistics and replays both numeric logs. Sustained
physical bouncing and tracking a real camera turn remain unverified.
