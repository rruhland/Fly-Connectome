# What does a previous game teach the camera clock?

Train each clock in the same order on the [TT775](../tt775_online_clock/README.md) carry stream. After completing the first four games, before each subsequent game, freeze the current model for queries from that assignment's TT756 record. Only the actual carry stream drives later updates. Evaluate on all 272 available queries from games 5–24. The first five column uses up to five queries per start. Errors are absolute differences in 60 Hz control periods from the later camera estimate. For chosen stroke changes we have matched [TT767](../tt767_slow_live/README.md) native outcomes.

| Observations used | All | First five | Slow group (16) | Changes | Saved / lost | First four at game 4 → game 24 | TT754 at end |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | .366 | .347 | .880 | 5 | 3 / 0 | .376 → .376 | .351 |
| Wins only | .121 | .122 | .496 | 10 | 6 / 0 | .120 → .117 | .114 |
| Faults only | .142 | .115 | .421 | 12 | 7 / 0 | .198 → .124 | .125 |
| Both, equal weights | .119 | .116 | .427 | 12 | 7 / 0 | .118 → .115 | .113 |
| Both, faults ×4 | .117 | .114 | .382 | 12 | 7 / 0 | .121 → .116 | .113 |

The first four games gave the clock a head start on later shots. Earlier timing accuracy held up over the remaining twenty games. The combined model improved overall accuracy over faults alone. Mistake updates improved slow-ball timing over wins alone and saved one more shot. Equal weighting achieved the same shot score. With only 16 such probes, the multiplier needs a separate test.

The earlier queries measure retention on training inputs. TT754 uses a different historical roster, with the same body and physics. TT756 probes can share trajectories with TT775 and informed development. No evidence here establishes cross-body transfer, retention of full games, or generalization to untouched assignments. The progressive evaluation order follows the principle in [River's evaluator](https://github.com/online-ml/river/blob/main/river/evaluate/progressive_validation.py). The score here uses a separate historical probe stream.

[Protocol](protocol.json) · [Report](summary.json) · [Code](../../scripts/experimental/tt776_clock_transfer.py). Run `python -m scripts.experimental.tt776_clock_transfer run` after TT775. Cost was 1.52 CPU seconds.
