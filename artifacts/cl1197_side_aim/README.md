# CL1197 · One camera adjustment recovered 11 starts and increased rapid turns

[Protocol](PROTOCOL.md) · [Setup](../../scripts/continual/side_aim.py) · [Replay](../../scripts/continual/side_aim_score.py) · [Results](results.json) · [Tests](../../tests/test_hand_prompt.py)

**Better framing helped without changing the drop.** On the same four simulated installations as [CL1190](../cl1190_hand_prompt/README.md), rotate the external lens upward five degrees about its horizontal axis once. This shifts the original center down by about 47 pixels at 540 px focal length. No hand prompts or extra waiting. Preserve position, focal length, camera clocks, wrist setup, controller and 32 offered releases. No real adjustment or automatic aiming tested.

| Installation | Starts | Powered seconds / pairs / triples | Hits | First drops with powered second | Median / best |
|---|---:|---:|---:|---:|---:|
| Original | 19 | 9 / 1 / 0 | 11 | 2 / 4 | 0 / 2 |
| Higher aim | 30 | 17 / 3 / 1 | 22 | 3 / 4 | 1 / 4 |
| Original with assisted hand changes | 30 | 17 / 2 / 2 | 23 | 3 / 4 | 1 / 4 |

All 36 held views showed both valid edges at the tenth observation vs 21 originally. Four held descents stayed inactive. Neither 118413 nor 118415 verified identity during the fall. No sustained preparation flags. One open run at the two-second horizon. The eight weakest drops produced zero hits. Gains of 2, 2, 4 and 3 vs original retained prior powered seconds and pairs. In matched windows rapid measured turns rose from 1.90 to 2.28/s and jerk per speed from 745 to 824, both above the 10% allowance. Against the assisted prompt the higher aim lost the triple on 118420 and increased both motion measures. Reject for promotion. Prioritize covering the whole vertical space from blade to fingers in later setup tests and evaluate movement at equal visibility.

Run `python -m scripts.continual.native_batch side_aim 0 1 2 3` and `python -m scripts.continual.side_aim_score`. Python CPU 158.39 s and 47.84 s, excluding Node and a failed verification. The original comparison required identical estimated delays despite changed calibration images. Recomputed both estimates from their observations. The first installation changed from 52 to 53 ms while its initial sensor age stayed at 49 ms.
