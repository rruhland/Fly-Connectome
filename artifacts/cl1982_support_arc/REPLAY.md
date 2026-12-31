# CL1982 · Optical evidence and replay

[Main study](README.md) · [Summary](summary.json)

## What changed in the observation

The earlier [CL1965](../cl1965_release_optics/README.md) check looks for the fingertips to spread in a particular view. Instead, [measure](../../scripts/continual/support_arc.py) foreground beside and underneath the ball. The observer keeps the empty Ready pair and samples the held ball's color. Each blurred ball pixel can be a mixture of that color and the corresponding empty pixel. Project the current pixel onto that range of colors. Consistent differences remaining after subtraction can reveal a fingertip or pad. First require visible support near the top of the held ball in at least one view. On a paired fall, check the lower arcs of both side and wrist images. The **arc** cue does not require fingers to spread sideways. See the [first](PILOT.md) and [second](TRANSFER.md) pilots.

The later **follow** cue also tests speed and change in vertical streak length. Its early reference comes from the first clear arc. A sphere moving at speed v across a shutter interval T gains approximately (vT)² / 12 in vertical variance. During descent under gravity that excess should grow roughly in proportion to distance fallen. A ball that has started braking can violate this relation. The method assumes steady lighting and background, stable color and lens geometry during the hold, and paired fresh marks. All observers use the delivered image batches and times. No case identity, release time, expected path, camera setting or contact reaches the player.

## When an apparent release is wrong

[Held test](TRANSFER.md) with independent comparisons on the same frames. Count any cue on the negative cases, even a late one. Use the first physical impact on the unpowered simulation as the deadline for the genuine cases. The visible controls include a one-second stationary wait, a slower carry, and three near-free-fall imitations in two orientations. Each of 14 presentation types repeats 24 times across twelve settings.

| Passive test | Timely / 72 | Visible false / 192 | Hidden false / 72 | All false / 264 |
|---|---:|---:|---:|---:|
| Strict | 34 | 102 | 36 | 138 |
| Paired motion only | 68 | 158 | 68 | 226 |
| Earlier cross | 22 | 1 | 42 | 43 |
| Side arc only | 65 | 51 | 65 | 116 |
| Both arcs | 62 | 1 | 63 | 64 |
| Require more descent | 19 | 0 | 21 | 21 |
| Check the streak late | 18 | 0 | 7 | 7 |
| Follow the earlier arc | 29 | 0 | 16 | 16 |
| Additional withdrawal check, post hoc | 62 | 0 | 63 | 63 |

Arc recognized 22 ordinary, 18 oblique and 22 vertical releases. The earlier cross check saw 20, two and zero. It also missed a supporting fingertip in setting nine. Arc gave a false cue on a closed grasp at the higher release in setting seven. Both lower arcs appeared clear while 79% of the original nearby wrist foreground remained. The [additional test](RETREAT.md) required each view to lose at least half of the original nearby foreground, with a small noise allowance. This removed the observed error and delayed four simulated release cues by 33 ms on the first nine settings. On the remaining three, the new requirement changed none of the genuine or visible-control decisions. There was no second visible arc failure there to test.

**The early evidence can be identical.** In 47 of 63 hidden false observations the complete delivered image and mark history was identical to the matched genuine release through the cue. An unresolved line lets the ball fall freely for 110 or 145 ms before braking it. With 110 ms, the first observable difference left a median 21 ms to an ordinary unpowered contact. With 145 ms it arrived a median 1.7 ms afterwards. None of the 72 first differences left the 67 ms to sustained elbow movement in the median public Desk activation. That movement interval is a comparison point. It cannot certify clearance.

## Real marks and an optical mismatch

The pinned [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) record contains eight activations. Over 100 ms through the first apparent low, 30 of 31 samples have a wrist mark. Seven of eight approaches exceed 1.45 times held size. Median peak 1.56, frame interval 32 ms and delivery to read 15 ms. On the raw synthetic scenes there are 69 readable lows and **zero enlarged approaches**. Median peak .96, interval 37 ms and delivery 23 ms. A loose subset of triple spacing, side speed, size, gap, lateral offset and wrist presence was satisfied at least 67 ms before the first host low on seven of eight records. This comparison is retrospective. The low is not contact. Missing pixels, wrist coordinates, activation selection and unknown exposure age rule out evaluating these cues from the normalized records.

[Separate stress](RADIUS.md) on 24 balanced offers, adding the earlier CL1954 relation between closing speed and apparent size. All decoded images in the passive comparison stayed unchanged. Of 23 readable approaches, 19 were enlarged, with median peak 1.48. Cross accepted 19 of 24 supporting fingertips because the permitted silhouette grew with apparent radius. Arc used the held size for that measurement and accepted none, though it still accepted the one closed imitator and 44 of 48 hidden controls. In full responsive play, timely starts were 19 arc, ten strict and five cross. Powers reaching one and two at 45 mm were 11 / 2, 5 / 0 and 3 / 0 respectively. For arc the 50 mm count was 9 / 2. This mark perturbation is a sensitivity test.

## Bringing in a ball, then pausing

On [24 additional approaches](ENTRY.md), start with empty cameras. Deliver every exposure as the fingers bring the ball down, stop and hold it for 130 or 300 ms before release. Keep the original height and rotate presentations. The first arc appeared before impact on 18 of 24, with no premature observations. Strict gave ten on time, two late, cross two on time. Paired without the image checks triggered once before release. Both pauses missed the same three arc settings. All were among the six with simulated packet loss.

On [those twelve offers](LOSS.md) retain every exposure on the same synthetic clocks. Arc gained five timely observations, from 6 to 11 with no loss. Strict went from 0 to 6 and cross from 2 to 4. Adding observations also changes detector history and exposure noise ordering. [Entry results](entry.json.gz) · [Complete delivery](retention.json.gz).

## Historical image checks

[Exact replay](history.json.gz) matched all earlier image digests and CL816 detection traces. On the CL1965 base quick example 19581003 the earlier cross observation mistook a supporting fingertip for a release. Arc rejected that example, detected both the ordinary and oblique releases, and accepted the invisible line at the ordinary drop time.

On [CL816](../cl816_release_identity/README.md) the fingers can retreat vertically. Of 32 genuine releases, arc saw 23 and 22 were before nominal arrival. Strict saw ten, eight before arrival. Cross saw none. Arc also triggered on seven of eight exact relabelings. On the 72 changed controls it gave 15 false cues, including five hidden supports and ten substitutions. This breaks down into seven, two and one when a replacement fell an additional 10, 30 or 50 mm respectively. No false arc on the still, ordinary carried, visible free-fall imitation or nearby separate object. Follow reduced the 15 to six but retained only three timely genuine observations. No action was attempted on these historical images.

## What is available on the existing setup

The pinned native edge-grip [Ready views](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/ready_views.py#L344-L401) retain up to twelve completed raw detections and unannotated color images in each view. The side field is `edge_color`. The wrist field is `wrist_color`, already rotated. The [offline reader](../../scripts/continual/support_arc_buffer.py) accepts immutable snapshots in this shape. Supply a known empty stationary pair once, followed by the measured blade center and major radius, clock and native rows for every read. Keep raw detector coordinates. The reader checks shape, order and delivery time and never opens a device, requests a movement or writes images. Missing images cannot establish separation. A blank ball detection alone cannot verify an empty scene.

In [36 synthetic cases](buffer.json.gz), the reader agreed with direct delivery on four observations across all 468 snapshots. Median .24 ms and 95th percentile 4.48 ms CPU per read, excluding decoding, detection, motor and court. No recorded native pixels were used. This offline interface has no live caller or authorization role.

For a repeatable synthetic comparison, use the [vision adapter](../../scripts/continual/support_arc_feedback.py) once per stationary scene. The [balanced tilt experiment](../../scripts/continual/support_arc_tilt.py) shows a complete responsive call. With a CL1958-compatible learned session and CL1965 synthetic image renderer, the optical component alone can be changed as follows.

```python
from scripts.continual.support_arc_feedback import Vision
from scripts.continual.support_arc_challenge import Delivery
from scripts.continual import field_session_score

motor.vision = Vision("arc")
camera = Delivery(rendered_view, motor.vision)
row = field_session_score.run(params, motor, camera)
```

For chronological optical replay with already paired public observations, use `vision.read(now, blade, frames, images)`. The images must be completed CL1965 `Images` in detector orientation. Acquire a new reference if the view changes. Keep camera and motor diagnosis separate from any authorization to move.
