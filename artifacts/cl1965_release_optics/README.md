# CL1965 · Seeing both sides of a pinch open

[Plan](PLAN.md) · [Wrist comparison decided before scoring](PILOT.md) · [Observer](../../scripts/continual/release_optics.py) · [Scorer](../../scripts/continual/release_optics_score.py) · [Totals](summary.json) · [Tests](../../tests/test_release_optics.py)

**In the staged pinch simulation, earlier descent and visible separation
increased powered pairs from 26 to 33 of 72 offers.** Ten gained,
three lost. The changed-camera gain came from the quick arm. On the
slower Desk arm both new pairs vanished at the 50 mm rise threshold.
This is a development observation with previously fitted motors.
On 144 supported descents and holds, the strict test gave 80 false
observations, the side opening test 49 and the additional wrist
check 25. It still accepted
one visibly supported ball and all 24 unresolved suspensions. Both
pinch checks missed every oblique and earlier vertical presentation.
**Do not use these cues as motion permission.**

## What the observer can measure

[CL1955](../cl1955_field_vision/README.md) requires three consecutive side
secants. The second of the four points must be at least 3 mm below rest.
This protects against a constant-speed lowering that starts partway through
an interval. On [CL1958](../cl1958_field_session/README.md) the stricter
check often loses the drop while waiting for another image.

The **paired** diagnostic keeps CL1955 registration, tracking, scale,
freshness and projected clearance. It estimates a fall origin from current
absolute descent with the usual free-fall equation. It checks the preceding
two side positions against that curve and compares the wrist displacement
at the wrist stamp, requiring a new measurement. Camera age remains an
assumed 40 ms, including on shifted cameras where it can be wrong. This
is a timing hypothesis. A hand can easily mimic the required motion.

The **opening** diagnostic additionally subtracts a decoded empty Ready
view from current pixels. While the ball is stationary, locate two bands
of foreground above and beside it. At the paired read require each band
to move outward by more than .18 held radii and less than 1.8. Require
the foreground component containing the ball center to fit inside an
envelope for a single, possibly blurred sphere. The **cross** diagnostic
adds the requirement that two regions on either side of the ball at its
equator appear clear in the completed wrist image. The wrist can expose
a projecting support hidden from the side. Requiring the entire wrist
silhouette to be isolated can also reject a free ball projected against
retreating fingers. All three candidate observations are evaluated
separately from strict. Missing images cannot supply a pinch observation.

## Responsive image comparison

[Full results](hands.json.gz) · [Frozen rates](../cl1956_field_rates/README.md).
Start the same 12 drops per arm in each camera condition and change
observations only. First impact is passive. Count consecutive powered
returns from impact two, each with upward face speed above 50 mm/s
and at least 45 mm rise before the next contact, expiry or horizon.
All starts count, including late cues at or after first impact.
Opening and cross issued identical command tapes on all 72 drops.

| Full JPEG, per 12 | Strict timely | Cross timely | Strict 1 / 2 / 3 / 4 | Cross 1 / 2 / 3 / 4 | Pairs gained / lost |
|---|---:|---:|---|---|---|
| Base quick | 11 | 12 | 11 / 11 / 6 / 3 | 12 / 12 / 6 / 3 | 1 / 0 |
| Base Desk | 9 | 11 | 7 / 0 / 0 / 0 | 8 / 2 / 0 / 0 | 2 / 0 |
| Base mixed | 11 | 12 | 9 / 5 / 1 / 0 | 9 / 4 / 1 / 0 | 0 / 1 |
| Shift quick | 4 | 11 | 6 / 6 / 3 / 2 | 12 / 11 / 6 / 4 | 5 / 0 |
| Shift Desk | 7 | 10 | 5 / 0 / 0 / 0 | 6 / 0 / 0 / 0 | 0 / 0 |
| Shift mixed | 2 | 12 | 5 / 4 / 1 / 0 | 8 / 4 / 3 / 1 | 2 / 2 |
| **All** | **44** | **68** | **43 / 26 / 11 / 5** | **55 / 33 / 16 / 8** | **10 / 3** |

Strict had 22 waits and six late starts. Cross had three waits and
one late start, with 26 new timely starts and two lost. Median lead
among activations rose from 25 to 53.3 ms, and from 6.7 to 35.8 ms
on the changed cameras alone. Only 12 cross starts left 67 ms,
compared with one strict. Neither left 133 ms. Paired timing without
the hand checks had 70 timely, one late and one wait, with 56 / 33 /
16 / 8 successful offers. That gain is a timing effect. The purpose
of observing fingers is to reject carried balls.

**Misses and losses.** Use zero-based indices. Base Desk 8 and shifted
Desk 7 lost a timely start because finger displacement was unavailable
even when paired timing passed. Shifted Desk 9 lacked
usable intervals. Shifted quick 9 started 3.3 ms after the first
contact and still recorded three subsequent powers. The mixed group
lost a pair on base 2, shifted 1 and shifted 2. Base quick 8 fell from
four to two. None reached eight. A stricter 50 mm threshold gives
37 / 25 / 11 / 5 strict and 51 / 31 / 14 / 8 cross, with zero Desk
pairs in either condition.

**Motion trade-off.** On the 48 drops with a common first 500 ms
of activity, each aligned to its own activation, the issued and
measured rates changed differently. The table averages per attempt
over all five axes, including uncommanded pan and roll. Rapid turns
use the CL1956 0.03 rad/s dead band and three-read window.

| Movement | RMS speed, rad/s | RMS jerk / speed, s⁻² | Rapid turns / s |
|---|---:|---:|---:|
| Strict issued | .398 | 602 | 15.67 |
| Cross issued | .415 | 578 | 16.50 |
| Strict measured | .281 | 514 | 11.88 |
| Cross measured | .289 | 509 | 12.13 |

Measured shoulder, elbow and wrist turn rates each increased slightly.
Over the full offers, measured rapid turns rose from 5.46 to 7.95 per
second, reflecting more activity too. Mean joint travel over the
following 15 held exchanges increased from 5.05 to 8.96 counts.
This is insufficient evidence for smoother movement or stable stopping.

## Which supports still look like releases?

[All passive observations](passive.json.gz). Keep the camera and arm
configurations of the twelve quick starts on both rigs. The hand
trajectories below are repeated controls under those same 24 settings.
Count the first observation from the warmup through +400 ms, with no
actions. False observations matter even when late.

| Per 24 presentations | Strict | Paired | Opening | Cross |
|---|---:|---:|---:|---:|
| Genuine outward pinch | 17 | 24 | 24 | 24 |
| Genuine oblique pinch | 18 | 24 | 0 | 0 |
| Stationary hold | 0 | 0 | 0 | 0 |
| Lower to 0.6 m/s and stop | 8 | 22 | 0 | 0 |
| Pinch following near free fall | 18 | 24 | 0 | 0 |
| Pinch opens over a supporting fingertip | 18 | 24 | 1 | 1 |
| Pinch opens with an adhesive pad behind the ball | 18 | 24 | 24 | 0 |
| Unresolved suspension | 18 | 24 | 24 | 24 |
| **False cues per 144 controls** | **80** | **118** | **49** | **25** |

Both image checks passed the [development screen](PLAN.md) of more
timely starts and powered pairs overall and on the shifted rig,
with fewer false cues overall. The side view alone missed all 24
rear pads. The wrist sectors caught those pads, leaving 13 false
observations of 72 controls on the base rig and 12 of 72 shifted.
Requiring the entire wrist silhouette to be isolated too yielded nine
false observations but just six of the 24 genuine broadside openings.

The hand, fingertip and pad controls approximating free fall accelerated
downward at 9.5 m/s² to 1.12 m/s and braked at 13 m/s². On base seed
19581003 the fingertip under the ball failed the side isolation
test at 133 ms but passed at 167 ms. The wrist silhouette remained
connected, although both lateral sectors appeared clear. **A visible
third support can be missed even in this simple rendering.**

For the suspension control a line below the sensor's resolution
contributes no pixels by construction. The ball follows the ordinary
trajectory through 110 ms, then brakes over 85 ms. On 18 of 24
offers **the paired decoded images were byte-identical to those
of a genuine release through the cross observation**. The remaining six first
differed on the observation read. Matching public histories force
equal decisions for the same observer state. No camera-only threshold
can discriminate those identical prefixes. These counts do not
estimate how often a real operator would encounter any of the controls.

## Why the timing improved

[288 bare proxy starts](proxy.json.gz) · [Diagnostic](DIAGNOSTIC.md) · [Analysis](../../scripts/continual/release_optics_report.py).
Exact reproduction of the frozen CL1958 strict outcomes, command tapes and
motion metrics, excluding computation times. Paired timing increased
pre-impact observations from 183 to 280, waits fell from 91 to seven, and
late observations from 14 to one. Median lead among all activations rose
from 28.3 to 55 ms. Starts with at least 67 ms rose from two to 63, with
none reaching 133 ms. These compare to the recorded median elbow and
wrist response times on Desk 65. An earlier start need not move the
relevant joint enough.

Of 64 previously missed acquisitions seen on the changed camera rig,
63 lacked the required 3 mm movement on the earlier point and one lacked
a fourth point. By the next read, 31 lacked a usable projection or
measurement near the face, 20 lacked an accepted side detection,
four lacked a new aligned wrist measurement and two failed the interval
test. Only seven still passed the paired timing check. The other
20 restored acquisitions on the base rig all lacked the 3 mm movement.

| Bare proxy, per 48 | Strict consecutive 1 / 2 / 3 / 4 | Paired 1 / 2 / 3 / 4 | Pairs gained / displaced |
|---|---|---|---|
| Base quick | 40 / 39 / 26 / 13 | 46 / 42 / 30 / 12 | 4 / 1 |
| Base Desk | 21 / 0 / 0 / 0 | 31 / 2 / 0 / 0 | 2 / 0 |
| Base mixed | 34 / 14 / 4 / 3 | 40 / 19 / 5 / 4 | 6 / 1 |
| Shift quick | 28 / 24 / 12 / 4 | 47 / 41 / 25 / 8 | 18 / 1 |
| Shift Desk | 15 / 0 / 0 / 0 | 24 / 1 / 0 / 0 | 1 / 0 |
| Shift mixed | 19 / 11 / 3 / 1 | 38 / 17 / 8 / 4 | 9 / 3 |

On the proxy, earlier timing raised powered pairs from 88 to 122,
displacing six prior pairs. Neither setting
had a powered first impact or a run of eight. These bare timings lack
finger observations. On the [36 bare JPEG starts](mjpg.json.gz)
strict produced 31 timely starts and 16 pairs. Paired produced 36
timely starts and 18 pairs, gaining three and losing one. Strict
matched every saved CL1958 command and outcome on these starts too.

## Timing alone fails on carried balls

[Earlier development controls](earlier.json.gz). On the CL1514 archived
camera batches, strict saw 11 of 16 genuine drops and zero of eight
0.6 m/s carries. Paired saw 15 of 16 and **four of eight carries**.
Median lead against a later measured low was 34.94 ms strict on nine
measurable starts and 68.28 ms paired on 13. The three CL1952 example
cues were 0, 33 and 0 ms from earlier activation for strict and
0, 33 and −67 ms for paired. No motion was reissued on those histories.

| CL1955 analytic challenge, each of 24 | Strict | Paired |
|---|---:|---:|
| Ordinary drop | 11 | 21 |
| Enlarged marks | 11 | 21 |
| Missing exposure | 5 | 10 |
| Confusing lateral mark | 5 | 15 |
| Still, absent, blade motion, frozen wrist, persistent swap, slow carry, each | 0 | 0 |
| 0.6 m/s carry | 0 | 23 |
| 1.2 m/s carry | 0 | 3 |
| Hand copying fall | 10 | 21 |

[Additional reuse](ARCHIVE.md) · [Earlier cameras](archive.json.gz).
On the twelve CL1954 archived JPEG trajectories the original, fixed-A
and shifted-B schedules produced 6 / 12 / 0 strict cues and 12 / 12 / 12
paired. Removing every fourth side detection gave 0 / 0 / 0 strict and
8 / 12 / 0 paired. Under both the 16 ms phase change and the added
losses the problem remained. Finger images are absent from these saved
marks. An opening observer cannot see a release on any of them.

## What was simulated

[Renderer](../../scripts/continual/release_optics_images.py). Preserve
CL1954 camera placement, raw 640 × 480 JPEG, wrist rotation, 11 exposure
samples and R8 image operators. Start with one empty image from each
stationary view before the 400 ms occupied warmup. Exposure times are
fixed by the simulator. A 30 Hz proposal does not demonstrate real-time
camera throughput. These experiments assume the background, registration
and light stay stable during Ready. Hand arrival before the lock is omitted.

Model fingers as straight capsules with 8–10 mm tip radii touching opposite
sides of the 20 mm radius sphere. Vary projected angle by about ±21°,
color and spread rate. The tips separate and withdraw upward. The
oblique challenge instead turns the pinch axis by about 65°. Occlusion order uses approximate tip depth. No full palm,
tissue mechanics, shading, contact forces or hand collisions are simulated.
The hand path is an evaluator stimulus. Policy inputs are time-stamped
completed images, marks, measured blade and public arm observations.
No actor reads the hand model, release time, rig, court or scores.

Apply each CL1956 rate function only to its original CL1958 group, without
updating any weight. The only changed input to the session is the optical
observation. Use separate sessions, sharing a simulated image stream while
their entire issued actions and activity flags agree. A diverged branch
restarts from the same initial state with its own closed-loop images.
This comparison does not change motion permission or schedule any
physical movement.

## Transfer to a different release presentation failed

[Historical images and phase controls](archive.json.gz) · [Reproduction](../../scripts/continual/release_optics_archive.py).
Regenerate all 112 [CL816](../cl816_release_identity/README.md) offers.
Both original camera digests and every detection trace matched.
Supply an earlier empty image, register the blade from the first three
visible faces, and discard wrist pairings outside CL1952 timing.
The simulated fingers remain at a fixed lateral spacing, including on
the retreat condition where they lift. Both opening and cross missed
**all 32 genuine releases**. Their zero false observations on 72
negatives and the eight exact relabelings therefore carry little weight.

Strict saw ten of 32 genuine drops, eight before nominal contact,
with nine false cues on 72 changed or held controls and three on the
eight exact copies. Paired saw 23 of 32, 22 before contact, with
31 false cues and seven on the exact copies. In particular, seven of
eight hidden supports and seven of eight 10 mm additional descents
looked like releases to the paired test. No actions used those images.

The staging in the new simulation assumes a visible pinch crossing
the side camera field, the two fingertips separating laterally and
a stable, unoccupied reference image of both views. The public Desk
65 summaries cannot verify these assumptions. They lack registered
pre-release images of both views. An ambiguous view needs an
independent way to establish clearance.

## Offline use

Create one observer for each held scene. Pass the completed public
side frames and their registered wrist matches to the same read.
Side images are BGR 640 × 480 and wrist images have already been
rotated to 480 × 640. Each `Image` carries its host stamp, processing
completion and pixels. Empty reference images precede all occupied
images. Reusing a wrist detection cannot establish a fresh descent.

```python
from scripts.continual.release_optics import Images, Observer

observer = Observer()
images = Images(empty_side, empty_wrist, tuple(side_images), tuple(wrist_images))
sample = observer.read(observation.time, observation.blade, observation.frames, images)
print(sample.reason, sample.outward, sample.side_clear, sample.equator_clear, sample.cross)
```

[CPU method](../../scripts/continual/release_optics_time.py). On eight
development draws with 12 repetitions, the 120 reads meeting paired
timing took a median 1.17 ms of CPU including the image checks, p95
1.49 ms. Other post-warmup reads took a median .022 ms. The paired
mark-only alternative took .019 ms on the 120 reads. Rendering, camera
transport, detection, commands, logging and scheduling are excluded.
The simulated delivery schedule is independent of measured CPU time.

## Reproduction and scope

Table-tennis, initial checkpoint 777098c8f with CL1958 inputs finalized
at 28d8319b6. All earlier studies are reused development inputs. The
CL816 sensor fit uses the CL711 simulated frames and public Desk 65
optical CSV at real-bouncing aa3cc1be. No private files, device
access, live supervisor changes, online motor learning or physical
validation. Neither camera changes applied to the same release nor
the same start across support types are independent trials.

Each compressed archive contains its input hashes. The [analysis](summary.json)
also stores the primary scoring file hashes. The scorers compare in
memory by default. To create missing results in an independent checkout,
use `--record` on the score, archive and report modules in that order.
Recorded CPU was 888.711 seconds for generation, analysis twice,
the proxy repeat, observer benchmark and final 85 tests, excluding
development, imports outside timers and child compilation. The
paired image archive reproduced the original CL816 digests. The
full proxy and numerical report reproduced byte for byte. From
repository root with the CL1958 environment and earlier artifacts, run

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
export PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
sha256sum -c artifacts/cl1965_release_optics/files.sha256
for mode in earlier proxy hands passive mjpg
do
  taskset -c 3 .venv/bin/python -m scripts.continual.release_optics_score "$mode"
done
taskset -c 3 .venv/bin/python -m scripts.continual.release_optics_archive
taskset -c 3 .venv/bin/python -m scripts.continual.release_optics_report
taskset -c 3 .venv/bin/python -m scripts.continual.release_optics_time
taskset -c 3 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_release_optics.py tests/test_field_session.py tests/test_field_vision.py tests/test_field_cameras.py
```
