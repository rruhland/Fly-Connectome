# CL2119 · Did the ball move on its own?

**The two cameras rejected all five fast hand reversals that previously fooled the learned player.** On the same 16 free controls the corrected image check kept every start at its original time. On 32 higher responsive offers it retained 30 starts, 25 powered openings and 10 pairs. A visibly supported ball could still pass in other lighting. **Keep this offline. No image check here establishes release or a clear path.**

![Selected decoded side and wrist regions of six synthetic releases and supported reversals](examples.png)

These examples were chosen to explain errors. The top two rows compare the same area of the fixed camera at two times. The next two do the same on the gripper. Red labels mark errors of the contrast rule. The fingers in the second column have opened and remain nearby. In the fourth, a pale glove covers the ball's center in the wrist view. The last two have a support reaching the far side of the ball. All accepted and withheld cases count in the comparisons below.

## What stayed playable

Each row covers the same 32 [CL2111 two-camera trials](../cl2111_reversal/IMAGES.md) across four simulated setups. Body and camera evolve under actual issued decisions for the entire history, with the original reversal policy as reference. A powered opening requires the next contact after the first passive rebound to have upward paddle speed above 50 mm/s and at least 45 mm of simultaneous rise and separation. A pair requires this twice in succession. No version reached a triple at that criterion.

| Start observation | Starts | Updating openings / pairs | Frozen openings / pairs |
|---|---:|---:|---:|
| Original impulse | 32 | 27 / 11 | 27 / 14 |
| First image check | 27 | 22 / 9 | 22 / 12 |
| Contrast correction | 30 | 25 / 10 | 25 / 13 |

Every retained start used the original read. The first image check displaced five openings, including two pairs. The correction recovered three, including one pair, and still displaced two openings, one a pair. Both misses were due to the wrist image. The frozen learner earned three more pairs under either image rule. The updating learner gained one pair and displaced four relative to freezing.

With contrast, 25 starts preceded a second contact by a median 200 ms. Five had no second contact. All four first offers started and two earned pairs. At a 50 mm criterion there were seven pairs updating and eight frozen. Two wrist areas of 0.184 and 0.164 squared radii just exceeded the 0.16 cutoff. This margin is fragile. Different learning histories after withheld offers changed commands on eight later starts relative to the original learner. All 30 activations expired optically. While targets stayed constant after expiry, 62 of 536 successive readings still showed movement in at least one joint. All lead times are from the consuming read, before simulated acknowledgment.

## Which cues were mistakes?

The ordinary and higher controls first reproduced all the earlier decisions. Across the eight higher [fast hand turns](../cl2111_reversal/HAND.md), the original impulse accepted five and both image checks withheld all eight. Across 16 true drops, the first check kept 15 and the contrast correction all 16.

The next 96 offers vary the optics, fingers, grip direction, brightness and shutter. Every row gives offers with a cue. A cue is desirable only for the first two rows. No arm moved during these challenges. The motion-only comparison requires a margin above 1.20 m/s on the same first impulse. This threshold exceeded all five previous fast-hand errors. On the 16 free controls it retained just one of eight ordinary starts and all eight higher starts.

| Scene | Offers | Original | Higher margin | First image check | Contrast | With center check |
|---|---:|---:|---:|---:|---:|---:|
| Free, hand lifted | 16 | 15 | 12 | 14 | 15 | 15 |
| Free, hand follows | 16 | 15 | 12 | 9 | 9 | 9 |
| Supported by fingers or a stem | 48 | 33 | 3 | 4 | 3 | 1 |
| Unresolved support | 16 | 13 | 1 | 13 | 13 | 13 |

The contrast rule and higher impulse margin tied on total free and visible-support counts. At ordinary height, the contrast rule kept ten genuine releases vs eight with the stronger impulse but admitted two supports vs zero. At the higher setting it kept 14 vs 16 with one support vs three. Its hardest false negatives were free balls with fingers moving down too. Original detections already missed two free drops. The first and corrected rules kept 23 and 24 of the 30 available cues. Both withheld most visible supported starts, yet accepted all 13 impulses with the support removed from the image.

The [center diagnostic](CORE.md) was devised after looking at these errors. It recognized the two pale gloves by low relative chroma in the wrist center. A thin support still passed. Even the extra vertical check missed the small change shown in the last column. The extra comparisons retained all 24 varied free cues, all 16 original free controls and all 30 accepted higher starts on rerendered waiting histories. This is a result on deliberately inspected failures. No changes were made to the previous image rules or their responsive scores.

## A different camera setup

The [last setup](WINDOW.md) uses a patterned background, white balance that differs across cameras, shading, rotated grip, diagonal supported motion and a 9.602 ms simulated delay on **every** policy. The same eight initial states recur at each height with one speed-dependent response model. No supported scene was used to move the arm.

Of 48 supported reversals, the original cue admitted 35, the stronger margin one, the side appearance test alone 15 and the wrist alone four. Both views together admitted zero. All 15 side mistakes were rear supports. All four wrist mistakes were pale gloves. No center diagnostic was used here.

Both the original and corrected views started on the same read on all 16 free offers. The stronger margin kept 13. Each first offer earned one opening, with a pair only at the higher setting.

| Shifted optics | Updating openings / pairs | Frozen openings / pairs | Median time from cue to second contact, updating |
|---|---:|---:|---:|
| Ordinary, eight drops | 6 / 1 | 5 / 1 | 147 ms |
| Higher, eight drops | 8 / 5 | 8 / 5 | 189 ms |

There was no triple. Both methods missed the same two ordinary openings after activation. Updating gained only the final ordinary opening. Interpretation of the higher setting depends on camera coverage and blade response. These simulations cannot guide physical drop height.

## Cost and verification

**The image decision could overrun the simulated delay.** The active study preserved the historical clocks and the shifted comparison allowed 2 ms more on each policy. On 97 first-impulse reads in the initial and varied controls, the complete contrast observer took a median 10.56 ms elapsed, 95th percentile 30.58 ms and maximum 34.64 ms on a shared CPU. The first rule took 1.59, 10.95 and 29.68 ms. Contention varied. In a separate [alternating replay](../../scripts/continual/isolation119_clock.py) of the six examples, 32 repeats each, the median extra thread CPU time compared to the original was 2.39 ms and exceeded 2 ms on 172/192 reads. Elapsed time for contrast alone was 6.42 ms median, with two outliers of 72 and 301 ms. These times exclude rendering, the underlying ball and face detectors, learning and exchange. Reported simulated returns do not establish performance with actual processing delays.

[Summary](summary.json) includes per-scene counts, waits, displacement, movement, controlled sensitivity and the timing distribution. All 11,520 simulated decisions reissued from numeric history and the recorded image measurements at the corresponding impulse. The shifted run shared trajectories only while the original observer independently reissued identical commands and learning state. Every underlying commanded trajectory was also replayed in the court. The scorer checked the selected images' measurements against their original runs. Producing runs recorded 1,451.85 CPU seconds, excluding setup outside timed sections, development checks, retries and tests.

**Decision.** Keep the two-view evidence as a diagnostic. Before considering another control comparison, test the color check against different ball appearances, skin tones, backgrounds and partial support, and charge each decision its measured delay. With unobserved restraint, visually plausible flight can coexist with support. An independent means of establishing clearance remains necessary.

## Observation and limits

The [observer](../../scripts/continual/isolation119.py) buffers only completed, matched images while waiting. On the first [CL2111 impulse](../cl2111_reversal/README.md), it picks the lowest observed ball center in each camera within 55 ms of the low end of the accepted rising secant. It compares these pixels with the same coordinates 215–410 ms earlier, choosing the frame nearest a 300 ms interval. The earlier pictures can still contain the held ball or some initial movement. The side scale uses the observed blade radius and 40 mm ball assumption. The wrist uses detected size bounded relative to the earlier wrist measurement if available.

* The first rule subtracts a local change in brightness per channel and counts extra foreground beside and above the ball. A long vertical margin allows blur. This can work even when the fixed camera missed the initial presentation.
* The [contrast rule](../../scripts/continual/isolation119_contrast.py) estimates gain instead. It tolerates streaks in the direction of the change at the center, tests both strong and weak foreground and extends both flanks below the center. Both versions require changes over at least 60% of the center, less than 0.16 squared radii of extra structure and usable earlier and current pictures in both views. The contrast test weights weak area by one quarter.
* The [later center check](../../scripts/continual/isolation119_core.py) asks whether the center colors agree across cameras and whether the streak above the ball fits the local color change. It is an additional diagnostic on existing impulses. The responsive runs use the first two rules only.

Each simulated offer gets a fresh observer. A withheld first impulse closes the offer. Later reversals cannot restart it. The [motion and expiry](../cl2114_rehearsal/README.md) after admission stay unchanged. These are fixed perception rules with the acquired CL2107 player. Updating and frozen refer to the player's existing memories. No backpropagation, hand or skin classifier, clean-scene image, force signal, true contact time, known release instant or simulated pose in the observation. The inherited ball and blade detectors still assume the orange ball and black face with red edge.

The [pinned camera code](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/ready_views.py#L357-L388) and [public camera comparison](../cl2085_ready_transfer/README.md) inform rotation, tracking and pairing. The views integrate 11 shutter samples, encode MJPG at 640 × 480, rotate the gripper image counterclockwise after decoding, track with the ordinary detector and choose the latest eligible completed wrist sample. Nominal side processing is 4.81 ms. Retain delivery gaps, empty detections, paired repeats and missing registration. The image check runs only with public frames still available in the processing path. Numeric Ready v3 detections alone cannot reconstruct it.

All hands are simplified shapes. The first controls use the exact prior fingers. [New presentations](../../scripts/continual/isolation119_scenes.py) include two sections per finger, a palm, clothing colors, changing angle, hand withdrawal or partial following, textured backgrounds, different gains, shutter times, lens changes, clock jitter and some dropped frames. They stress the image detector. They omit articulated tissue, contact mechanics of the hand, grasp stability and real interreflection. The supported paths reverse under 22–44 m/s² braking. The rear stem has a 2–4 mm radius before the final shift. The invisible case removes its pixels. Each scene has only the same eight initial conditions per height. Nominal and raised releases, variants and installations reuse earlier states. This is development evidence. No hardware, launcher, physical setting, grip or operating-procedure change.

## Reproduce

[Plan](PROTOCOL.md) · [Varied images](VARIATION.md) · [Contrast follow-up](CONTRAST.md) · [Changed setup](WINDOW.md) · [Center diagnostic](CORE.md) · [Scorer](../../scripts/continual/isolation119_score.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the earlier public artifacts. Verify the checked-in results with the first block. For the full second block use a separate checkout with the CL2119 generated files absent. Producing runs refuse to overwrite. Keep the Markdown plans. Timing fields vary with host scheduling.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_isolation119.py
sha256sum --quiet -c artifacts/cl2119_isolation/files.sha256
```

```sh
taskset -c 3 .venv/bin/python -m scripts.continual.isolation119_trials
taskset -c 3 .venv/bin/python -m scripts.continual.isolation119_play
taskset -c 3 .venv/bin/python -m scripts.continual.isolation119_scenes
taskset -c 3 .venv/bin/python -m scripts.continual.isolation119_repeat
taskset -c 3 .venv/bin/python -m scripts.continual.isolation119_window holds
taskset -c 3 .venv/bin/python -m scripts.continual.isolation119_window play
taskset -c 3 .venv/bin/python -m scripts.continual.isolation119_examples
taskset -c 3 .venv/bin/python -m scripts.continual.isolation119_review
taskset -c 3 .venv/bin/python -m scripts.continual.isolation119_review controls
taskset -c 3 .venv/bin/python -m scripts.continual.isolation119_clock
taskset -c 3 .venv/bin/python -m scripts.continual.isolation119_score
```
