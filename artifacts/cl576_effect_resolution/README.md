# CL576 · Learning one distinguishable effort from contact experience

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/effect_resolution.py) · [Verifier](../../scripts/continual/effect_resolution_score.py) · [Evidence](results.json) · [Tests](../../tests/test_effect_resolution.py)

From 256 readable table encounters estimate the normal response slope e in a tool-relative frame. Model residuals include sensor noise, spin and omitted physics. Convert their scaled median absolute deviation into an effort by dividing by the slope 1+e of outgoing speed against surface motion. The resulting .12347 m/s is constant across incoming speeds. This tests an exploratory action scale. It makes no request for the next velocity, height or placement. The direction and choice of one unit are designed. The CL575 clock, starting pose, optical calibration and experimental mask remain.

| Flights | High − | High + | Shifted − | Shifted + | Total |
|---|---:|---:|---:|---:|---:|
| Learned effort unit | 7 | 16 | 14 | 8 | 45 |
| Same, empty inverse | 7 | 4 | 6 | 5 | 22 |
| Fixed .1 m/s | 9 | 17 | 13 | 12 | 51 |
| Steering alone | 5 | 4 | 5 | 6 | 20 |
| Speed maintenance | 9 | 15 | 13 | 16 | 53 |
| Stationary | 3 | 2 | 2 | 3 | 10 |

The effort unit improved over steering on all four. Its advantage over an empty joint inverse survived removing the best gain. It lasted to the six-second limit on high positive and shifted negative, while fixed lasted to the limit on high positive alone. The fixed comparator won the flight count by three per rig. Reject the scale as an improvement. Keep the fixed effort to isolate where body experience matters. The zero-shot claim is limited to initial memory. Extensive bounce simulation informed this design.

Use CL524 settings and run `python -m scripts.continual.native_batch effect_resolution 0 1 2 3` then `python -m scripts.continual.effect_resolution_score`. Reported CPU seconds were 305.06.
