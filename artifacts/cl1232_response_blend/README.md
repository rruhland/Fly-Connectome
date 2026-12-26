# CL1232 · Responding to a changed rebound during the movement

[Protocol](PROTOCOL.md) · [Training and simulation](../../scripts/continual/response_blend.py) · [Player](../../scripts/continual/response_blend.cjs) · [Replay](../../scripts/continual/response_blend_score.py) · [Tests](../../tests/test_after_motion.py) · [Results](results.json)

**Using the current optical estimate improved direction. Carrying a previous estimate into this particular movement cost three powered hits.** None of the mixtures regained a powered fourth contact. No change to the standard player.

Fit two Gaussian likelihoods from the first optical estimates in [CL1228](../cl1228_motion_lessons/README.md), means .683 and .792 on 27 and 28 examples with pooled variance .000363. The short-response likelihood weights the [CL1229](../cl1229_movement_field/README.md) movement. The long-response likelihood weights the earlier joint response model with steering. This association was chosen after studying results in the same development rooms. Both readouts propose bounded increments from the current public state. Mix them before the final receipt. A previous estimate is used until a current one arrives in the adaptive variant. The fresh variant removes previous estimates from both the mixture and the movement. Equal weights retain the previous estimate inside the movement only. All update the arm response estimates.

| Player, 32 drops | Powered second | Through third | Fourth touches after a pair | Through fourth | Powered hits | Edge endings |
|---|---:|---:|---:|---:|---:|---:|
| CL1227 carry | 29 | 8 | 8 | 2 | 40 | 11 |
| CL1229 recent | 30 | 15 | 8 | 0 | 45 | 23 |
| Previous then current evidence | 28 | 12 | 12 | 0 | 40 | 15 |
| Current evidence only | 29 | 14 | 13 | 0 | 43 | 13 |
| Equal weights | 29 | 9 | 9 | 0 | 38 | 12 |

Using earlier evidence got two pairs on the twelve restoration drops compared with five for current evidence only. Both had two pairs on the four first offers. On the 389 active mixture reads after an optical estimate in the adaptive player, the higher weight always matched the intended simulated response class. Of the other 220 reads, 31 had no earlier estimate and 57 favored the wrong response class. These are repeated reads within drops. Correct classification after the change did not recover all of the lost movements.

Current evidence alone retained five .66 pairs and made more fourth contacts than CL1229. It lost one powered second and three specific pairs against CL1229. Matched rapid turns increased from 2.25 to 2.53 per second and jerk divided by speed from 591 to 682 per second squared. With earlier evidence the corresponding rates were 2.19 to 2.98 and 591 to 671. All three mixtures had a preparation flag on 122722. The next test should tackle fourth-contact timing while preserving directional control. Avoid a sweep of the likelihood width.

Run `python -m scripts.continual.response_blend fit`, `python -m scripts.continual.native_batch response_blend 0 1 2 3` and `python -m scripts.continual.response_blend_score`. Python CPU 2.16 s fit, 606.27 s generation and 141.36 s verification, excluding Node.
