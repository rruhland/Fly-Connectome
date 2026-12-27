# CL1713 · Can a blurred ball reveal the return sooner?

**Reject the added shape features for control.** At the first near-face image they gave 10 timely forecasts in 32 simulated returns, but also called a return on 11 of 16 sticking controls. Waiting for the next image improved coverage of the two different rebound times. Full shape then scored 17, below 21 using a simpler measure of blur. Both made zero false calls on sticking balls at that read.

[Protocol](PROTOCOL.md) · [Image measurement](../../scripts/continual/exposure_shape.py) · [Movies and measurement extraction](../../scripts/continual/exposure_shape_render.py) · [Recorded measurements](views.json.gz) · [Scoring](../../scripts/continual/exposure_shape_score.py) · [Full forecasts](results.json) · [Tests](../../tests/test_exposure_shape.py)

![Matched release pairs have much more similar early forecasts than actual times. The following image separates the early forecasts on all 16 pairs.](separation.svg)

## What changed in the camera measurement?

[CL1708](../cl1708_row_exposure/README.md) found that moving the entire exposure eight milliseconds earlier could erase the visible sign of a returning hop. Try to read the fraction of exposure spent at different heights directly from a delivered image. A reversal could concentrate this distribution near one endpoint. A blur distribution alone cannot fix the order of movement.

Use one empty image of the level, still paddle and three held images for each camera. Assume those intervals are available. In a narrow strip centered on the ordinary detection, project the measured change from the empty image onto the color difference expected for the held ball. Average across columns to obtain an approximate vertical coverage profile. Model it as a mixture of shifted copies of the held profile. Solve for 37 nonnegative weights totaling one with 16 Richardson–Lucy iterations. This one-dimensional approximation omits perspective changes, sideways movement, clipping and row-dependent sampling in the inverse. A moving paddle would change the reference.

This adapts the image formation idea in [Tracking by Deblatting](https://doi.org/10.1007/s11263-021-01480-w) and the authors' [known-template estimator](https://github.com/rozumden/deblatting_python/blob/2536898810cfd1d75b0bed6acac30533981c08da/deblatting.py#L283-L355). Their code uses a different solver. A [physical bouncing project](https://github.com/Yakamoz-27/rebot-b601-pingpong/blob/f664090d3b18217b80473c806ac9fcab21b4e671/tools/dm_scratch/camera.py#L244-L268) models distinct near-paddle losses during approach and departure. Its [90 Hz calibrated stereo camera](https://github.com/Yakamoz-27/rebot-b601-pingpong/blob/f664090d3b18217b80473c806ac9fcab21b4e671/docs/en/04_vision_and_ekf.md#L10-L39) differs from these inexpensive, asynchronous views. No external model or weights were used.

## A bounded test

Each camera pair sees two distinct releases. Each release branches at first contact into a sticking ball, a .49 rebound and a .72 rebound. Within the triple all views use identical timing, noise, trajectory and pixels before any exposure can see the branch. The stationary paddle is idealized. Drops start 16.7–23 cm above contact, with small lateral drift, gravity and no spin. These are passive hops with no motor. They cannot establish active lift, retention or transfer to hardware.

Use [CL1708's renderer](../../scripts/continual/row_exposure.py) with 640 × 480 MJPG, rotated wrist, seven samples per 21–31 ms shutter plus fractional row offsets, exposure age 41–56 ms, 33.28 ms nominal spacing, independent phase and ±1.3 ms jitter. Camera pairs have simultaneous or ±32 ms row traversal. Both are available for the first 30 Hz read at least 4.81 ms after their respective stamps. These are simulation assumptions. [CL711](../cl711_desk_cameras/README.md) detectors operate on each decoded view. There is no empirical radius adjustment. All 3,240 measured crops had an ordinary ball detection, a favorable result unlike public Desk 65.

Use the first side gap below 3.6 held radii following a gap above four, then the next side image as the primary decision. Use the independent latest delivered wrist observation at each read. Include the last earlier high mark. Readouts use relative positions, size, side gaps, availability and stamp age at decision. Spread adds [CL1582's unsigned chroma spread](../cl1582_chroma_speed/README.md). Moments further adds the fitted distribution's mean and standard deviation. Shape adds skew and the sum and difference of its two soft tail masses. Mirror reverses the two signed shape terms at inference. Older wrist substitutes the preceding wrist image and its time. Both use the fitted shape model unchanged.

Fit linear bounce and time readouts on 60 movies from ten camera pairs. Training uses known simulated outcomes and physical times. Test features never include labels or camera settings. Both readouts have a free intercept and ridge penalty 12 on standardized columns. Only rebounds train the timer. No update after training. All 48 movies from eight different setups yielded both decisions. Each pair of cameras is one group. Matched continuations are correlated.

## Does the extra information help?

Call a return if the linear score is at least .5 and predicted lead is at least 100 ms. Credit it if actual lead is also at least 100 ms and timing error at most 33.33 ms. Timing MAE in ms uses all 32 returns, including rejected and late forecasts. False calls refer to 16 sticking controls.

| Features | First correct | First false | First MAE | Next correct | Next false | Next MAE | Next correct on first / second releases |
|---|---:|---:|---:|---:|---:|---:|---:|
| Centers and sizes | 3 | 16 | 46.5 | 16 | 2 | 30.6 | 9 / 7 |
| Spread | 1 | 15 | 46.2 | 21 | 0 | 19.8 | 10 / 11 |
| Moments | 3 | 13 | 45.6 | 20 | 0 | 17.3 | 7 / 13 |
| Shape | 10 | 11 | 43.9 | 17 | 0 | 20.3 | 6 / 11 |
| Mirror | 9 | 13 | 47.3 | 18 | 3 | 28.0 | 10 / 8 |
| Older wrist | 7 | 15 | 47.2 | 19 | 0 | 21.1 | 10 / 9 |

From the first image to the next, median time remaining fell from 186 to 153 ms. All 32 initially had at least 100 ms. Only 27 did on the next image, losing five weak opportunities. Shape then gained six and displaced five against centers, gained three and displaced seven against spread, and gained one and displaced four against moments. Removing the most favorable setup erased the one-call advantage over centers. For top-first, simultaneous and bottom-first rooms respectively, shape earned 4/12, 7/8 and 6/12, spread 7/12, 6/8 and 8/12. Camera geometry and releases also differed. These comparisons cannot isolate scan direction.

## Was the earlier gain really discrimination?

[Additional comparison](PAIRS.md) · [Pair audit](../../scripts/continual/exposure_shape_pairs.py) · [Results](pairs.json) · [Chart](../../scripts/continual/exposure_shape_plot.py)

Across 16 matched pairs, the mean actual difference in return time was 92.93 ms. Every difference exceeded two commands, so identical forecasts cannot cover both. Four first decisions had identical input vectors for all three continuations. With an older wrist that number rose to ten. Shape initially ordered 10/16 pairs correctly, but its median predicted difference was 1.67 ms and no pair had both forecasts within tolerance. Its ten timely individual calls fell to four when swapping the two forecasts, or seven when replacing their predicted leads by the pair mean. The early score detects some association. It is insufficient to establish a reliable turn.

At the next read every model ordered all 16 correctly. Shape's median predicted difference reached 70.71 ms. Swapping the forecasts cut its 17 correct calls to one. Only eleven pairs still had time on both trajectories. Shape delivered both timely calls on four pairs, against five spread and seven moments. The measured advantage depends on the target chosen.

**Stop.** The primary prediction screen failed. No additional shifted or masked movies, policy rollout or deployment. Even the simple spread assumes favorable raw imagery. The [opposite apparent size response on Desk](../cl1708_row_exposure/README.md) and wrist loss remain unresolved. The public recordings contain normalized marks without pixels for testing this inverse.

## Reproduce

From the repository root. The first two commands verify the cached measurements and both scores. Rendering is optional. To regenerate in a copy without the generated files, run the rendering module first, then the two scoring modules, adding `--record` to each. The optional `scripts.continual.exposure_shape_plot` module writes the figure when absent.

```sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src:/workspace/scratch/cl709/cv
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m scripts.continual.exposure_shape_score
.venv/bin/python -m scripts.continual.exposure_shape_pairs
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_exposure_shape.py
.venv/bin/python -m scripts.continual.exposure_shape_render
```

One numerical thread. CPU seconds including interpreter startup were 53.73 for generation, .35 for scoring, .23 for the paired check, .39 for verification, 1.00 for seven tests and 1.88 for the plot and preview. Total 57.58 excluding inspection. Per detected crop the image feature calculation including spread took .76 ms median and 2.50 ms p99. That excludes detection, transport, reference creation and controller work. No real-time guarantee. [File hashes](files.sha256).
