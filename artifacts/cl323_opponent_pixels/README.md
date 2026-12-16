# CL323 · Opponent motion helps anticipate height more than lateral position

[Plan](PROTOCOL.md) · [Visual features](../../scripts/continual/opponent_pixels.py) · [Native replays](../../scripts/continual/opponent_pixels_trials.py) · [Forecasts](../../scripts/continual/opponent_pixels_score.py) · [Result](results.json)

Replay all 85 CL242 frozen earned replies from 28 starts. The arm knows it earned credit on the tick after its shot landed legally. At that tick take the three most recent actual 30 Hz stereo exposures. Use color calibrated by inspection of CL312 launch 15639, also present here, to find the dark moving blade above the table. Keep center, area and second moments of each eye and their changes. A detection requires at least 18 consistent pixels per eye per frame. This environment-specific feature has no test under new lighting, clothing or gear.

**Coverage and cost.** The original camera used its ball-centered crop on 252 of 255 stereo exposures. 249 pixel masks exactly matched full rendering. Both sensors met the detection requirement on 74/85 decisions including all 11 previously identified low misses. Detection is a proxy for visibility. Neither native location nor segmentation labels enter it. Three pairs of RGB masks and timestamps are archived per input. Commands reissued under native physics matched all events and placement logs. The six public ball samples immediately before each receipt matched prior records. The additional full stereo capture under load took 28.79 ms median and 99.30 ms p99. Color detection and moments cost 2.37 ms median and 12.39 ms p99. Use existing frames if revisiting this. These timings exclude regression and the other camera processing.

**Forecast.** Ridge regression on completed earlier launches in archive order, excluding every example from the queried start. History carries from A to B. Predict the ordinary public camera player's future estimate at the later incoming cue. This is a public forecast target and can itself be wrong. Mean, ball and body (outgoing optical track and joint references), and a shuffle of the available earlier visual features control for biased forecasts and extra capacity. On no read fall back to ball and body. With no prior data predict center at height 1.1 m. No physical state or native labels in the regression. Median lead at receipt was 32 ticks before the cue and 13.75 before opponent contact, dropping to 14 and 3.875 on low misses.

| Arrival error, cm | Full plus ball and body | Existing crop plus ball and body | Ball and body | Shuffled | Historical mean |
|---|---:|---:|---:|---:|---:|
| A, 55 | 24.2 | 24.0 | 25.4 | 24.7 | 23.3 |
| B, 30 | 23.8 | 23.7 | 25.1 | 28.9 | 25.6 |
| All, 85 | 24.0 | 23.9 | 25.3 | 26.2 | 24.1 |
| Low misses, 11 | 25.7 | 25.6 | 30.0 | 31.7 | 29.8 |

Stop this combined predictor. Overall mean Euclidean error fell only 4.9% against ball and body. Absolute lateral error changed from 18.56 cm to 18.34 cm while height fell from 13.46 cm to 11.56 cm. On the selected low misses, height error fell from 21.0 cm to 13.1 cm. This exploratory difference does not establish that earlier movement saves returns. In CL274, even individual preparation given the future at receipt recovered only four of these eleven using earlier practice options.

Run `python -m scripts.continual.native_batch opponent_pixels_trials 0 1 2 3` under CL161 settings then `python -m scripts.continual.opponent_pixels_score`. 298.54 worker CPU seconds and 107.57 elapsed seconds for capture. Primary proposed and ran the pilot. No measured model costs.
