# CL2041 · An earlier camera cue can still mistake a held ball for a free drop

On the original [CL2037](../cl2037_desk_transfer/README.md) simulated images, the learned cue picked up all 24 releases before impact, including all 12 oblique presentations, and rejected all 60 visible supports. It also signaled on **all 12 hidden suspensions**. In changed scenes it missed 14 of 36 free balls and signaled on 12 of 72 visible supports. **Keep this an offline optical measurement. Never use it to authorize movement.**

[Protocol](PROTOCOL.md) · [Fit](FIT.md) · [Observer](../../scripts/continual/release_sight41.py) · [Readout](../../scripts/continual/release_sight41_score.py) · [Results](summary.json) · [Tests](../../tests/test_release_sight41.py)

## What the two cameras see

The simulated arm waits in stationary Ready. Over 13 calls at 30 Hz the observer receives only completed, registered side and wrist images, an earlier empty image per view, ball and face detections, blade reference and host time. Both 640 × 480 cameras use 11 subsamples per exposure, MJPG, actual image operators and the usual wrist rotation. Paired detections can be missing, delayed or repeated. The observer never receives hand geometry, simulated state, type of offer or motion label. The renderer computes free-ball contact times for evaluation. All arm inputs are zero.

The feature extractor compares each image to its empty reference, subtracting the component consistent with a blurred sphere of the measured held color. It counts the remaining foreground in three concentric bands and 24 angular sectors. Opposing sectors, occupancy, changes from the held reference and overlap yield 28 features per view. The pooling is invariant to shifting or reversing the common **sector indices**. Visibility, estimation of a mark, and vertical descent remain view-dependent.

Use a fresh tracked pair on the original paired criterion or on earlier evidence of at least 10 mm side descent and 1.5 mm wrist descent. Of 96 development offers in 12 separate setups, 272 eligible calls included 49 on free drops. Balance each represented trajectory and each class. Leave entire setups out in turn. Select the threshold above or at the greatest negative score with strict exceedance. Among linear and Gaussian kernel ridge fits, the joint linear readout with regularization .03 reached 24 of 36 timely on those folds, with zero visible errors by selection. Refit once and [lock inputs](inputs.sha256) before testing. Exclude hidden suspensions from fitting. No backpropagation or online update.

## Results on every offered trajectory

A positive counts if its first signal arrives strictly before contact. Count any signal in all 13 calls on negatives. The original panel reproduces CL2037 images and earlier criteria by exact hash and flag checks. Positive columns show ordinary, oblique and, where available, a third free ball with opposed rounded fingers moving alongside it. Each entry is out of 12. The first panel has five visible support conditions per setup. The changed panel adds an opposed moving pad touching the sphere and changes grip angle, withdrawal, finger curvature and color, mount, timing and background. Multiple offers share each setup.

| Method | Original timely | Visible errors /60 | Hidden /12 | Changed timely | Visible errors /72 | Hidden /12 |
|---|---:|---:|---:|---:|---:|---:|
| CL1965 strict | 6 / 6 | 24 | 7 | 5 / 5 / 5 | 36 | 7 |
| CL1965 paired | 12 / 12 | 47 | 12 | 12 / 11 / 12 | 58 | 12 |
| CL1965 cross | 12 / 0 | 0 | 12 | 2 / 0 / 0 | 1 | 2 |
| CL1982 lower arcs | 12 / 12 | 0 | 12 | 12 / 4 / 2 | 6 | 12 |
| CL1982 with withdrawal | 12 / 11 | 0 | 12 | 12 / 4 / 2 | 5 | 12 |
| Earlier motion alone | 12 / 12 | 48 | 12 | 12 / 12 / 12 | 60 | 12 |
| Side appearance only | 0 / 12 | 0 | 0 | 10 / 4 / 5 | 22 | 10 |
| Wrist appearance only | 12 / 12 | 0 | 12 | 11 / 11 / 4 | 14 | 11 |
| Learned on paired timing | 12 / 12 | 0 | 12 | 9 / 6 / 4 | 11 | 9 |
| **Learned, earlier eligible** | **12 / 12** | **0** | **12** | **9 / 9 / 4** | **12** | **9** |
| Also wait for speed consistency | 4 / 3 | 0 | 6 | 1 / 1 / 1 | 1 | 1 |

Side-only and wrist-only appearance still require fresh paired motion evidence. Relative to lower arcs, seven timely detections were gained and three lost on changed setups. Two visible errors were corrected and eight introduced. The 12 changed errors include zero still holds, one carried, one copied descent, three lower supports, three rear contacts and four moving pads. The opposed pads either touch at one end or have a 10–19 mm physical gap on each side in the changed scenes. These are synthetic silhouettes. There is no deformable hand, force measurement or physical release validation.

## Is there time to respond?

On the original 24 offers, median first evidence came 133 ms after release, leaving 60 ms before contact. The median for paired or lower arcs was 37.5 ms of lead. The learned readout left at least 33 / 67 / 100 ms on 20 / 11 / 0 offers. On the changed 36 offers its median lead among 22 detections was 40.8 ms, with 16 / 6 / 0 leaving those margins. Strictly more than one and two complete reads remained on 15 and 6. Waiting at least 52 ms of exposure time and checking a later downward speed against free fall made 17 original and 19 changed signals late.

In the active CL2037 stock history, 58 of 60 activated and 22 showed at least half a count of pitch change strictly before first contact. The first drop of each setting took one or two reads from start to that threshold. If this same response delay held after each earlier cue, it would fit before passive first contact on **18/24** original releases versus 10 for paired or lower arcs, 15 for wrist appearance, and zero after the extra consistency check. Count 200 ms as simultaneous with an impact at 200 ms. This calculation assumes unchanged response latency and passive impact timing in both presentations. It does not demonstrate movement, powering a hit or control-loop deadlines. There is no matched active response for the changed setups.

The invisible suspension first matches free fall, then brakes at 110 ms. Until the first different completed packet, both the pixels and public history are identical. The learned readout fired within this indistinguishable interval in 10 of 12 original settings and three of 12 changed ones. In the original panel the median lead at the **first differing packet** was only 13.3 ms. Ten differing packets arrived before contact, three left more than a read, and only two accommodated the matched historical delay. Even distinguishing the pair perfectly at that point would usually leave insufficient time. These examples delimit what the camera data alone can establish.

## Changing only the hand color

In a [post hoc check](COLOR.md), four installations sharing one assigned BGR color accounted for all 12 false visible cues and all four nearby detections. With the original color, learned cues covered 12/12 free balls and 12/24 visible supports there. Re-rendering those same 40 offers with each of two other assigned colors reduced visible errors to 0/24 each time, but also cut coverage to 4/12 and 3/12, including 0/4 nearby each time. Earlier motion alone still saw 12 and 11 releases. Pixel contrast affects the detector and the readout. Changing color exposed that sensitivity within these selected settings. It does not establish performance on real hands. [Details](color.json)

## Reproduce

Use the [CL2037 environment](../cl2037_desk_transfer/README.md) at the repository root with its existing artifacts. Run the check below. For a fresh recording use a separate copy containing the dependencies and only Markdown and shell files in this study's artifact directory. Omit `--check`. CPU timings vary. The compressed files retain image hashes, public markings, per-call descriptors, scores, and the trajectory-level checks. Timed simulation, fit and final analysis used 346.64 CPU seconds, plus 82.68 for the color comparison. This excludes tests, inspection and rerunning the timing summaries. The observer alone used a 95th percentile of 4.28 and 4.08 CPU milliseconds per call on the original and changed panels, excluding rendering, mark extraction and fitted scoring. The changed maximum was 47.55 ms. These figures do not establish real-time performance.

```sh
bash artifacts/cl2041_release_sight/reproduce.sh --check
```
