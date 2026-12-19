# CL637 · The forecast retrieves a useful effect, but returns are imprecise

[Protocol and source](PROTOCOL.md) · [Policy](../../scripts/continual/motor_bridge.py) · [Trial](../../scripts/continual/bridge_trials.py) · [Audit](../../scripts/continual/bridge_score.py) · [Tests](../../tests/test_motor_bridge.py) · [Results](results.json)

Keep just 20 learned values per incoming cue, four per joint. Use the displacement of the commanded reference, tracking error, encoder velocity and last input observed at the forecast tick. Signed local affine attention reads these values. For each remaining duration, regress the next action on these quantities relative to the current reference and on the last two inputs, tracking error and velocity. Supervise from the actual consequences of successful and failed [practice movements](../cl636_action_sense/README.md). The learned body map is shared across the five axes. The policy sees a public forecast and chosen direction, elapsed ticks, encoders and command references. It uses no demonstration action sequence at inference.

| Controller | Hits | Legal | Stable | Saves | Lost wins |
|---|---:|---:|---:|---:|---:|
| Rolling including optical revision | 88 | 69 | 64 | 0 | 0 |
| Matched practice | 86 | 39 | 30 | 2 | 32 |
| Omit recent state from regression | 82 | 33 | 22 | 1 | 37 |
| Average remaining increment | 87 | 33 | 22 | 2 | 38 |
| Only historical data for body | 88 | 43 | 32 | 1 | 27 |
| Rotate effect values among cues | 4 | 0 | 0 | 0 | 69 |

Stable requires the same controller to win again after shifting initial ball height both ways by 1 mm with fresh arm feedback. The balanced comparison here concerns the five new arms. The rolling reference has a second camera packet. A useful cue association survives compression. Adding all the matched body observations gave no advantage over the smaller historical set. The gate failed. [CL639](../cl639_effect_spacing/README.md) isolates execution. No online claim.

The original audit compared the 46-cycle callback with a 72-cycle padded reissue. Two slots stopped on closest-approach differences beyond the command window for misses. Matched both windows at 46 and reran every slot. Exact native agreement and independent reconstruction of 23,498 nominal commands passed.

Run `python -m scripts.continual.native_batch bridge_trials 0 1 2 3` then `python -m scripts.continual.bridge_score`. Primary design, implementation and verification. Recorded CPU 131.54 s.
