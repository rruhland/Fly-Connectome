# CL216 · Four encoder changes rescue the current stroke

[Plan](PROTOCOL.md) · [Movement](../../scripts/continual/first_motion.py) · [Native trials](../../scripts/continual/first_motion_trials.py) · [Evaluation](../../scripts/continual/first_motion_score.py) · [Record](results.json)

**Learning how the arm moves in normal practice helped on the first attempt after a calibration change.** Every test starts blind. Begin the same direct joint program, observe four 60 Hz encoder changes and give the controller one more tick to compute. Use the [earlier body model](../cl203_motion_steps/README.md) trained on 103 separate normal strokes to predict those readings under 21 possible wrist scales. Average in proportion to the agreement, then pursue the current reference of the nearest calibrated program within joint and rate limits. No rollouts or privileged measurements at decision time. Every alternative executed the same physical prefix for five controls.

The measured shifts are .75 and 1.25 around −π/4. They are absent from the inference grid and present in the available correction programs. The interface changes how wrist angles and targets are reported, preserving actuator dynamics. This tests a known class of sensor and command changes. The motor uses its original public precision at onset and adaptation uses readings rounded to 4096 counts per turn.

| Choice | Later legal / stable of 110 | Rapid legal / stable of 122 |
|---|---:|---:|
| Original | 48 / 32 | 55 / 46 |
| Always join lower | 44 / 35 | 53 / 49 |
| Always join higher | 32 / 26 | 49 / 45 |
| Peak encoder speed | 52 / 43 | 71 / 66 |
| Capped movement prediction | 45 / 35 | 54 / 50 |
| One practice stroke | 45 / 37 | 58 / 53 |
| 103 stock strokes | 60 / 49 | 76 / 70 |
| 103 varied strokes | 60 / 49 | 76 / 69 |
| Reversed estimate | 19 / 12 | 29 / 26 |
| Informed after five | 60 / 50 | 76 / 70 |
| Informed from start | 60 / 50 | 76 / 70 |

For the varied model, gains less displaced wins were 18 − 6 and 22 − 1 against original. Net gains survived removing the most favorable launch against each predeclared simple comparison. Against peak speed these were still +6 and +3. On unaltered inputs it matched 30/55 and 38/61. On the first per launch across both scales, 23 → 24 of 46 and 30 → 38 of 66. Different scale trials share initial states. Stable requires nominal success and both ±1 mm height shifts with the same controls.

**Most gains came from the lower scale.** Later low rose 15 → 30, high fell 33 → 30. Rapid low rose 19 → 38, high 36 → 38. Recognition was 96/110 and 100/122. It did not need perfect identification to tie informed legal totals. Stock practice tied or did slightly better than varied practice. These are two archived onset panels, with neither whole games nor between-test learning. [CL217](../cl217_motion_carry/README.md) adds that memory test.

Recount with `python -m scripts.continual.first_motion_score`. The first_motion_trials module generates missing shards. 1,956 native branches and scoring took 84.39 CPU seconds. The label informed uses the known scale only for comparison.
