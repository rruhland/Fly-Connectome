# CL313 · More recovery contacts, one net extra legal return

[Protocol](PROTOCOL.md) · [Native interventions](../../scripts/continual/game_contrast.py) · [Audit](../../scripts/continual/game_contrast_score.py) · [Results](results.json)

On all 17 online CL312 attempts replay the factual commands to each cue and change a single motion request. The recovery branch starts earlier at legal credit and pursues the initial reference until the cue. The observed incoming estimate is held constant for that diagnosis. Native events before the cue matched on every branch. Rebuilding the baseline recovered all commands through the movement and all events through resolution. These conditional choices cannot be added into a streak.

| Intervention | First eight contact / legal / target | Nine later contact / legal / target |
|---|---|---|
| Actual | 8 / 6 / 4 | 5 / 3 / 3 |
| Add drive | 8 / 6 / 4 | 5 / 3 / 3 |
| Subtract drive | 8 / 5 / 5 | 4 / 2 / 2 |
| Aim higher | 8 / 6 / 4 | 5 / 3 / 2 |
| Aim lower | 8 / 6 / 5 | 5 / 3 / 3 |
| Higher with more drive | 8 / 6 / 3 | 5 / 3 / 2 |
| Return to initial reference | 8 / 6 / 4 | 8 / 4 / 4 |

No tested change saved either immediate failure. On 14263 the baseline landed 4.4 cm short of center and extra drive landed 2.2 cm short. On 11689 those distances were 28.9 and 3.7 cm. Higher aim together with more drive still failed. The issue includes the conversion of motion to outgoing direction and speed. Reaching a reference is insufficient.

Later shots had a separate problem. Every miss saturated some joint for 15–24 cycles before forecast contact. Moving to the initial reference rescued two legal returns but displaced one, below the threshold. Even choosing after seeing each outcome offers only five of nine legal. Avoid tuning these gains. Seek the smallest earlier movement that preserves access to likely future goals and measure both extra contacts and displaced legal returns on different launches. A second run should batch the native prefix work. Full prefix replays used 378.10 worker CPU seconds across 119 comparisons.

In the CL161 environment run each slot 0–3 of `python -m scripts.continual.game_contrast SLOT`, then reissue the decisions with `python -m scripts.continual.game_contrast_score`.
