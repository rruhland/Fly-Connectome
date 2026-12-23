# CL716 · Learning from the motion helped more than adding the current image

[Protocol](PROTOCOL.md) · [Image reconstruction](../../scripts/continual/settling_switch.py) · [Predictor and scoring](../../scripts/continual/settling_switch_score.py) · [Per-trial scores](results.json)

**Retain the learning comparison. Do not use it to correct the arm.** The model predicts average vertical blade speed **relative to the encoder estimate** between 67 and 100 ms after the current read. The earlier [CL715](../cl715_visible_settling/README.md) had just 27 ms of physical lead. Here there is one memory across unannounced changes and returns, no condition input. Outcomes arrive from past images as they become available.

| Mean absolute error, mm/s, flexible with camera shake | Online | Frozen after two | Reset each time | Encoder inputs | Keep last visual speed | Zero |
|---|---:|---:|---:|---:|---:|---:|
| Initial 51–52 | 29.81 | 29.81 | 38.64 | 32.72 | 88.89 | 48.11 |
| Changed 53–56 | 27.25 | 30.72 | 35.77 | 28.81 | 61.80 | 38.96 |
| Restored 57–58 | 24.47 | 23.24 | 33.85 | 24.65 | 66.65 | 41.02 |
| All six after the switch | 26.32 | 28.22 | 35.13 | 27.42 | 63.42 | 39.64 |
| First five reads of those six | 29.66 | 31.68 | 44.79 | 31.21 | 50.74 | 44.79 |

All 131 eligible forecasts on 53–58 were available. We weight attempts equally. Continuing to learn reduced error 25.1% against resetting and 6.7% against freezing. Both pass the separate 5% screen. Omitting the strongest attempt reduced the advantage over freezing to 4.1%. On the two returns the frozen fit did better on average. The current visual features gained only 4.0% over using encoders and previous commands with identical visual training labels. This misses the 10% requirement. Removing whole-frame shake also missed at 4.1%. The rigid control with shake yielded 0.91 mm/s online error.

## Evidence boundary

The public [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) reads, issued pitch lift and encoder-based lift are measured histories. Images, apparent shake, flexible displacement, changed camera and 27% higher oscillation frequency are synthetic. There is no ground truth about the user's real tool compliance here. The offline scene uses [CL711](../cl711_desk_cameras/README.md) interpolation between known marks for ball appearance and occlusion. The learner sees only finished images by each recorded read. Exposure age is assumed known at 40 ms. The first frame at ready is synthetic. The fixed camera has a textured static background. There is no motor intervention, real-time throughput test, or evidence of a better hit.

The regressors use the four latest changes in measured lift, previous target error and change, and three recent visual residuals. The encoder control zeros those last three inputs. New observations update the fit only when **both** future endpoints of a past forecast can be interpolated from available measurements, rejecting gaps over 80 ms. The predictors share no state between the rigid and flexible controls. Tests truncate prefixes, remove scoring truth and verify the actions of the predictor are unchanged. Independent review reproduced all three score groups. About 10.44 Python CPU seconds.

Use the CL711 environment with the pinned public Git object for re-rendering. Scoring runs alone with NumPy and the saved records.

```sh
for i in 51 52 53 54 55 56 57 58
do
    python -m scripts.continual.settling_switch "$i"
done
python -m scripts.continual.settling_switch_score
python -m pytest -q tests/test_settling_switch.py
```
