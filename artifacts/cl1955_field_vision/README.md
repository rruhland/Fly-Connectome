# CL1955 · What two cameras can tell us before the next movement

**The stricter test missed 5 of 16 archived drops and triggered on 10 of 24 synthetic hand paths that initially copied free fall.** It stayed quiet on eight archived carries at 0.6 m/s. A measured descent can still occur while fingers touch the ball. The observer cannot independently authorize motion.

This is an offline observation study using reused development examples. No motor was driven, no performance was learned or graded, and no protected supervisor or physical setting changed. A visible rise or low cannot establish contact or energy transfer.

## How much time remains?

Each CL1514 panel contains two drops and one carried descent. Four rooms were observed under two clocks. The paired clocks are repeated scenes. We use only the available detector marks, the consuming feedback times and the first three observed blade centers and radii. Unknown processing completion is represented conservatively by that read. No scenario, release bit, simulated position, stored command or outcome enters the observer.

| Optical cue | Drops seen | False cues on carries | Measurable lead | Median lead | ≥67 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Early side descent | 16/16 | 8/8 | 14/16 | 93.04 ms | 14/16 |
| Initial two-view test | 15/16 | 4/8 | 13/16 | 68.28 ms | 8/16 |
| Two-view test requiring visible movement throughout acceleration | 11/16 | 0/8 | 9/16 | 34.94 ms | 1/16 |

A hand moving at constant speed can look accelerated when the first velocity interval includes a pause. The [follow-up](FOLLOWUP.md) requires the first point on the acceleration measurement to be displaced at least 3 mm from the stationary baseline. Four previously recognized drops were lost, seven further cues were delayed by one read, four were unchanged and none were added. Neither two-view test showed 133 ms of lead on a graded drop. All 11 stricter starts also had a later measured upward turn. These are timestamp comparisons under an assumed camera age. The previous player drove these archived movements.

The three synthetic [CL1952](../cl1952_field_receipts/README.md) examples yielded stricter cues 0, 33 and 0 ms from their recorded activation. Their remaining leads were 80, 26 and 24 ms. One interrupted example is included. Only the post hoc reporting uses those activation origins.

### Physical public extracts

The [Desk 65 CSVs](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) lack wrist coordinates and dates, absolute image centers and full pre-release histories. **No two-view test is possible on these physical extracts.** Our separate side-only diagnostic uses the normalized ball-to-face displacement and radius ratio. It cannot check the ball's absolute rise or authorize a start.

Across all 8 activations, 205 active feedback polls and 21 additional waiting reads with optics, we inspected all 225 optical records. Nine active polls had no new frame. Eight batches had multiple frames. The relative track retained 193 detections, including 19 enlarged detections over the full histories. A large mark can still be a different object. The observed leads below are milliseconds from a consuming read to a future low after subtracting the stated camera age from the low's host timestamp.

| Assumed age | Median early side cue to first low | At least 67 / 133 / 200 ms | Median relative rise to second low | At least 67 / 133 / 200 ms |
| --- | ---: | ---: | ---: | ---: |
| 20 ms | 93.94 | 5 / 0 / 0 | 126.92 | 7 / 4 / 3 |
| 40 ms | 73.94 | 5 / 0 / 0 | 106.92 | 7 / 3 / 1 |
| 60 ms | 53.95 | 2 / 0 / 0 | 86.92 | 7 / 3 / 0 |

Counts are out of eight. The reported median elbow, wrist flex and shoulder response times were 67, 133 and 200 ms respectively. For the paired attempts 51 and 52 the relative rise left 96 and 182 ms at the nominal 40 ms delay. An available interval is no guarantee of enough displacement. We have no denominator of total releases, untriggered drops or held negatives on this real setup.

A visible low is a strict local minimum of the relative gap within 76 mm of the face, with adjacent valid observations at most 85 ms apart. Separate lows by at least 100 ms. When a blank immediately precedes the near-face rise we reserve an unknown low and withhold that grade. This avoids counting a later trough as the first. We use the public held ball radius for Desk 65 and a 76 mm effective blade radius to grade development camera distances. Future lows never affect inference.

### Controlled stress tests

Each case crosses three starting heights, two side periods (32 and 48 ms) and four positions in the frame schedule. Feedback is 30 Hz. The camera lag is 40 ms. These are analytic, synthetic detector marks. No hidden trajectory enters the estimator.

| Case | Early cue /24 | Initial two-view /24 | Stricter /24 |
| --- | ---: | ---: | ---: |
| Ordinary fall | 24 | 20 | 11 |
| Enlarged marks in descent | 24 | 20 | 11 |
| Missing side exposure during early fall | 21 | 10 | 5 |
| Lateral distractor during fall | 23 | 14 | 5 |
| Absent, static, or persistent lateral swap, each | 0 | 0 | 0 |
| Moving blade only or fixed wrist mark, each | 24 | 0 | 0 |
| Carry at 0.25 m/s | 12 | 0 | 0 |
| Carry at 0.60 m/s | 24 | 14 | 0 |
| Carry at 1.20 m/s | 24 | 2 | 0 |
| Hand copying free fall for 120 ms | 24 | 20 | 10 |

On all 96 positive challenges no stricter start preceded the analytic crossing by 67 ms. Comparing marked position to known synthetic height during clear and enlarged descents gave 0.14 mm median absolute height error and 4.17 mm/s median vertical speed error on 192 fresh estimates. The feedback-time projection had 0.39 mm median error on 102 available forecasts. Six exceeded the heuristic error scale (median 12.82 mm). These simplified marks share the estimator's scale and timing assumptions. This cannot calibrate physical uncertainty.

## Reusable interface

```python
from scripts.continual import field_receipts as fr
from scripts.continual.field_vision import Observer

observer = Observer(image_age=.040)
raw = fr.load("artifacts/cl1952_field_receipts/example/001.json")
for event in fr.iter_events(raw):
    if isinstance(event, fr.Observation):
        estimate = observer.observe(event)
```

Use one observer per held scene. The equivalent camera-only entry point is `observe_frames(time, blade, frames)`. It accepts a feedback time in seconds, the held blade's x,y and major radius in pixels, and an ordered tuple of CL1952 `Frame` values. Empty batches are valid. Side marks are already registered on 640×480. Wrist marks are already rotated to 480×640. A missing blade precludes measurement. The observer reads no `active`, logged point, command or summary metadata.

| Estimate field | Interpretation |
| --- | --- |
| `time`, `stamp`, `age` | Feedback time, host stamp of latest accepted side mark, and seconds from its estimated exposure midpoint through feedback. Age includes `image_age`. |
| `offset`, `velocity` | Rightward and upward displacement in metres and speed in m/s relative to the visible face at the latest accepted exposure. Vertical distance is center to center. Nominal contact near 26 mm is an assumption. These are two image-plane components. Depth is unresolved. |
| `projected`, `crossing` | Short estimate at the feedback clock, unavailable near possible overlap or beyond 95 ms age. A crossing indicates uncertainty about extrapolation. Absent estimates remain `None`. |
| `sigma`, `reason` | Heuristic metric error scale and observation status including uncertainty, enlarged, missing or stale measurements. The estimate can hold a prior reading for up to 135 ms. Always check its date. |
| `candidate`, `engage`, `confirmed` | Early side-only diagnostic, single-read stricter fall cue, and remembered initial cue. Remembered onset says nothing about current visibility. |
| `rebound` | One-read near-face turn after confirmed onset, requiring an approach, subsequent relative separation and upward motion of the registered ball center. |

Scale comes from held ball sightings or an initial blade-based estimate. Motion uses frame intervals. A downward streak up to 1.75 times held radius can contribute on an established, laterally consistent approach. It cannot start a new track. A possible near-face crossing suppresses projection. The stricter cue requires a stationary reference, independently dated wrist descent and a continued measured fall. These tests do not inspect hand pixels, prove identity or preserve a controller state.

## Verification

From the repository root with Python 3.10+, pytest and the pinned local Git object, run

```sh
python -B -m scripts.continual.field_vision_score
python -B -m pytest -q -p no:cacheprovider tests/test_field_vision.py
sha256sum -c artifacts/cl1955_field_vision/files.sha256
```

The scorer compares regenerated evidence byte-for-byte. `--record` only creates missing files. [Inputs](inputs.json), [scores](scores.json), [physical side diagnostics](desk65.json), [CL1514 panels](panels.json) and [challenge cases](challenges.json) are separate. All 23 tests passed. Verification used 0.402 CPU seconds and tests used 0.959 on CPU 2, excluding development. The observer itself uses the standard library alone.
