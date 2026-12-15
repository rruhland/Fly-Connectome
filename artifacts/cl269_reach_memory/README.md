# CL269 · Predicting how far the return travels

[Plan](PROTOCOL.md) · [Model](../../scripts/continual/reach_memory.py) · [Chronological comparison](../../scripts/continual/reach_log.py) · [Results](results.json)

The six recoverable losses in CL268 all landed short and all had a successful alternative changing only the joint rate. Predict depth by canceling tangential velocity error under the CL241 adjustment and applying the original impulse to the normal component. Project to table height with drag. Learn a linear correction from the fifth outgoing camera reading of an original stroke. Test on other launches and only add the current launch to the log when it is over. Each panel supplies prior practice for the other. When predicted depth falls below .15 m use the faster movement. All decisions use public forecasts, body readings and earlier original-player feedback. This is a recommendation evaluated against archived actions. The learner never receives the alternative outcome.

| Method | Legal A / B | Stable A / B | Saved / displaced legal | Mean absolute error in m A / B |
|---|---:|---:|---:|---:|
| Original or physical estimate | 40 / 17 | 36 / 13 | 0 / 0 | .295 / .364 for physical |
| All earlier tracked strokes | 41 / 18 | 38 / 14 | 2 / 0 | .209 / .268 |
| Global correction | 40 / 18 | 37 / 14 | 1 / 0 | .235 / .255 |
| Frozen practice | 41 / 18 | 38 / 14 | 2 / 0 | .247 / .276 |
| No prior | 41 / 18 | 38 / 14 | 2 / 0 | .213 / .301 |
| Earlier wins | 40 / 18 | 36 / 14 | 1 / 0 | .205 / .275 |
| Earlier faults | 40 / 19 | 35 / 14 | 3 / 1 | .376 / .309 |
| Binary linear | 40 / 17 | 37 / 13 | 0 / 0 | — |
| Always drive | 39 / 17 | 36 / 13 | 6 / 7 | — |

**Stop this decision.** The full predictor changed nine choices relative to frozen practice and eight relative to starting cold. All three had the same counts of legal and stable returns in each panel. The global residual tied full legal returns on B. The first five legal counts remained three and two for full and original. Errors compare predicted depth with the estimate from the later camera measurement on the 64 tracked original shots only. No claim of true landing accuracy on misses or any change to live streaks.

Run `python -m scripts.continual.reach_log` under CL161 settings. .41 CPU seconds.
