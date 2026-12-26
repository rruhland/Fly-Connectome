# CL1208 · How the SO-101 moved under the same commands

[Download the full local HTML report](https://github.com/rruhland/Fly-Connectome/raw/refs/heads/table-tennis/artifacts/cl1208_arm_match/desk65.html) · [Setup guide](../../docs/reconstruction/BOUNCE_CHECKS.md) · [Protocol](PROTOCOL.md) · [Report tool](../../scripts/continual/arm_match.py) · [Replay](../../scripts/continual/arm_match_score.py) · [Results](results.json) · [Tests](../../tests/test_arm_match.py)

**Keeping earlier experience and continuing to learn reduced next-read error on all eight activations compared with starting over each time.** It beat a fully frozen profile on seven of eight. This compares predictors offline on the same movements. The controller and arm received no new commands. The [Desk 65 recording](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) has already informed development.

| Policy for predicting movement | Mean absolute error ° | Held targets ° | Carry wins / 8 | Mean benefit after omitting largest gain ° |
|---|---:|---:|---:|---:|
| Carry and update | .07079 | .04989 | — | — |
| Freeze after 41–50 | .07882 | .05883 | 7 | .00669 |
| Learn from 51 onward | .08001 | .05917 | 7 | .00453 |
| Restart each activation | .10921 | .07341 | 8 | .03533 |
| Carry linear fit only | .08688 | .06499 | 7 | .01402 |

All predictors start with the same table-derived response. The first four include [similar movement corrections](../cl1203_setup_review/README.md). The freeze holds both learned components constant while feeding actual commands and measurements. Restart still updates within each attempt. Error pools 197 intervals on three pitch axes. The last column weights each remaining activation equally. Against freeze the sole regression was on 54, by .00190°. Against learning from 51 it was on 52, by .00152°. This isolates benefits of earlier real recordings and subsequent updates. It does not isolate transfer from table tennis.

## Abrupt shoulder reversals

At around 300 ms in 51 and 52 the shoulder reversed on unchanged targets. The nominal [simulated arm](../cl1207_response_spread/README.md) reproduced none of six abrupt turns. The carried predictor called two correctly, had one false call and missed all three on unchanged targets. Purple points are one-step forecasts based on the latest actual reading. Brown is a simulation given only the commands. Horizontal positions use the corresponding read number on the real clock. All three joints are available for each evaluated recording in the downloadable report.

![Shoulder on activation 51](shoulder-51.svg)
![Shoulder on activation 52](shoulder-52.svg)
![Shoulder on activation 53](shoulder-53.svg)
![Shoulder on activation 56](shoulder-56.svg)
![Shoulder on activation 57](shoulder-57.svg)

The local check needs NumPy and OpenCV. Run `python -m scripts.continual.arm_match path/to/readings.csv --history 10 --html review.html` when the first ten recordings are for earlier experience. For the research reproduction run `python -m scripts.continual.arm_match_score` with Node and the historic Git object. It checks all 18 nominal trajectories against the Node equations, the frozen predictions against an independent lookup and carried and fresh metrics against previous replays. Python CPU .30 s excluding Node.
