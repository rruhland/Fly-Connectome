# CL1492 · Could the cameras see which way the ball spins?

[Protocol](PROTOCOL.md) · [Renderer and reader](../../scripts/continual/rotation_optics.py) · [Per-trial decisions, clocks, scales and pins](results.json) · [Tests](../../tests/test_rotation_optics.py)

**Keep initial spin hidden and preserve a common opening.** With one conspicuous dark disk on a synthetic orange ball, a two-camera reader identified the sign on 90 of 448 trials by 100 ms before the estimated crossing. It abstained 358 times. The two signs gave **identical JPEG histories in both views on 27 of 224 pairs**. Under early occlusion this rose to 124 pairs. The public records cannot confirm that a logo even appears on the user's ball. The result supports occasional information in idealized images. It cannot establish a reliable cue for the first command.

## Evidence and assumptions

- [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) contains rounded coordinates, presence flags, host frame and read times, and estimates of when the ball crossed the initial plane. The videos are private. No contact switch, exposure timestamps, texture samples, spin measurements or calibrated focal lengths are available. Seven R8 attempts had estimated crossings. Only two left ≥100 ms at activation. ID 51 lacks a crossing and stays unscored. The 100 ms screen is motivated by the observed elbow response of 66–100 ms and wrist response of 100–199 ms on the seven. Crossing uncertainty alone was explored over ±30 ms by Desk 65. The moving face can meet the ball earlier.
- The [camera code](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/cameras.py#L191-L215) requests 640 × 480 MJPG at 30 fps and can request exposure −5. [Ready](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing/ready_views.py#L334-L365) supports automatic exposure and left-rotated wrist images. The physical R8 host period was about 32 ms and the previous R7 period about 48 ms. [Desk 02](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk02) documents difficulty recovering color under short exposure. No conclusion here warrants a camera change.
- [CL711](../cl711_desk_cameras/README.md) supplies **assumptions** of a 31 ms shutter, 40 ms midpoint-to-host age, 565/245 px focal lengths and initial camera poses. For these reconstructed heights the held center is 0.49–0.51 m from the side camera and 0.23–0.30 m from the wrist. The narrower projected span is 47 px side and 37–43 px wrist. A front-facing 8 mm disk spans about 7–10 px. During exposures including some released motion available at 100 ms lead, median translation between the first and last of eleven samples is 6.3 px side, 3.3 wrist. CL711 underproduced the real enlarged marks.
- [CL1491](../cl1491_spin_pair/README.md) established identical *processed* histories before contact. Take the four [development launch draws](../../scripts/continual/as_placed.py) 142001, 142010, 142019 and 142028. Their |ωx| values 28.75, 21.37, 33.38 and 20.34 rad/s imply 37–61° per 32 ms and 36–59° **within** 31 ms. This need not alias at ordinary cadence. Translation and loss of the same visible feature matter. These are simulation interventions. The actual spin distribution is unknown.
- [Gossard et al., SpinDOE](https://github.com/cogsys-tuebingen/spindoe#ball-stencil) provide a stencil to reproduce their dot pattern and track dots and a logo. That makes surface landmarks a relevant idea to test. Their instrumented ball gives no evidence about visible markings in these drops. This screen borrows no detector, training data or performance estimates.

## What survives by the decision time?

Each clock has 32 random starting directions and both signs for each direction. Counts below are correct signs out of 224 positive and 224 negative assignments, plus the number of opposite-sign pairs whose entire available coded crop sequences are identical. All other signed assignments at this deadline were abstentions, with zero wrong. All simulated trials reuse the same seven published timing histories.

| 100 ms lead | Positive | Negative | Exact pairs / 224 |
|---|---:|---:|---:|
| Side only | 32 | 37 | 94 |
| Wrist only | 12 | 18 | 52 |
| Both, 8 mm disk | 39 | 51 | 27 |
| Both, 4 mm disk | 2 | 11 | 39 |
| Both cameras 20 cm farther | 30 | 39 | 26 |
| Both occluded through 20 ms after release | 0 | 0 | 124 |
| 4 ms exposure, same light level in image | 55 | 59 | 39 |
| 48 ms cadence, 46 ms exposure, 60 ms age | 0 | 0 | 53 |
| 20 ms age | 46 | 55 | 12 |
| 60 ms age | 21 | 27 | 44 |
| Gentle ±5 rad/s, no other rotation | 0 | 0 | 48 |
| Blank ball | 0 | 0 | 224 |

Any single answer on an identical balanced pair loses at least one assignment. Even allowing perfect decisions elsewhere gives a ceiling of 72.3% under the occlusion stress and 94.0% in the reference. These bounds apply only to these rendered histories. Differing bytes need not be readable, or identify spin when initial orientation is unknown. For example, shortening exposure helped the reader while increasing the number of identical pairs. A shorter shutter samples less of a mark entering or leaving view.

| R8 clock | Estimated crossing after activation, ms | Side / wrist images at 100 ms lead | Correct / 64 | Exact pairs / 32 |
|---|---:|---:|---:|---:|
| 52 | 102 | 4 / 4 | 22 | 1 |
| 53 | 94 | 3 / 3 | 13 | 2 |
| 54 | 120 | 3 / 2 | 16 | 4 |
| 55 | 49 | 2 / 2 | 17 | 4 |
| 56 | 43 | 2 / 1 | 8 | 6 |
| 57 | 38 | 2 / 1 | 6 | 2 |
| 58 | 83 | 3 / 2 | 8 | 8 |

With both cameras and the large disk, the first active read gave 117/448 correct. At 67 ms lead the count was 120. At the last pre-crossing read it was 153, with 52 positive vs 101 negative. None were wrong on this roster. The zero-spin marked control produced **six false calls in 224** by the last read, all wrist, and zero at 100 or 67 ms lead or activation. The blank control stayed silent. The gentle control is below the reader's nominal rate threshold by design. The sign imbalance, false calls and late availability argue against treating apparent confidence as calibrated.

## Method and limitations

For each public read before the estimated crossing use side frames consumed by then, including preactivation readings down to the beginning of the extract. No extrapolation to earlier held frames. For the wrist use a seeded independent 32 ms clock and the logged presence flag, allowing 1 ms for processing. The slow case resamples both clocks with 5 ms side and 1 ms wrist allowance. Never count a timestamp twice. In the stress occlusion both views lose entire frames whose first sample precedes release plus 20 ms. These are synthetic visibility assumptions. The two exposure-age sensitivities were added after seeing the reference.

Set the held center height to the maximum recorded gap through activation times 20 mm. Fit gravity-only fall time to 26 mm above the initial face. Keep both lenses fixed during the approach. Each clock draws uniform directions by normalizing 32 independent Gaussian triples and cycles through the four spin vectors eight times. Compare +|ωx| with −|ωx|, matching the other two components, orientation, timestamps and pixel noise. Integrate the near ray intersections with a rotating spherical cap and silhouette at eleven subframes. Use a neutral background, CL711 gain, three-level noise standard deviation, Gaussian blur and quality 86 JPEG in blocks aligned to raw sensor orientation. The synthetic ball has no seam, highlights or fine print.

The reader gets an isolated 128 px square crop, its position and nominal lens geometry, a favorable localization and calibration assumption. It estimates the orange bounds, locates a dark centroid within the central 86% of the estimated radius and back-projects a visible surface normal. For one view compare the angle in the yz plane between detections 18–80 ms apart. Require a turn above both 0.31 rad and 9 rad/s times the interval, below 2.9 rad. Reject conflicting signs or absent evidence. Exposure truth, release time, labels and crossing estimates stay in the renderer and grader. The paired-byte check is an evaluator diagnostic only. For the still condition both slots in each pair represent the same stationary orientation and are counted once.

Practical decision fails the [screen](PROTOCOL.md) on coverage and missing physical corroboration. This single reader is no limit on what a different estimator could recover. Actual fingers, changing grip, lighting, camera motion, jitter, detector loss and computation time can all matter. A useful follow-up would require independently authorized evidence of recurring surface features, motion correspondence and label quality before a controller experiment. No devices, private images, motor changes, learning, play or qualification here.

## Reproduce

From the repository root with the pinned public Git object, Python 3.12, NumPy 2.5.4 and OpenCV 4.12.0 available, run

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.continual.rotation_optics | cmp - artifacts/cl1492_rotation_optics/results.json
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rotation_optics.py
```

**Verification and cost.** All paired calls and packet-equality lists reproduced on a second full run after adding scale summaries and counting each zero-spin control once. Six focused tests passed, including a fresh two-view render of clock 52. Recorded CPU time was 49.14 s for the full first run, 48.85 s for verification, 3.54 s for final tests, 3.28 s for earlier test runs and 8.47 s for timing and reference pilots. Total 113.28 CPU s, excluding exploratory inspection and interpreter overhead for the pilots.
