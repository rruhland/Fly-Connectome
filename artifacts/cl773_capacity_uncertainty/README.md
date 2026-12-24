# CL773 · Uncertain flex timing alone did not eliminate the 16 cm speed margin

[Protocol](PROTOCOL.md) · [Evaluator](../../scripts/continual/capacity_uncertainty.py) · [Results](results.json)

At 11 reads, allowing both flexible responses while keeping one common reference history still left 348 mm/s available against the 317 mm/s needed for restitution .70. Requiring that the rigid cases also work lowered the estimate to 234 mm/s. The latter exceeds the 156 mm/s needed at .84. Every one of the twenty initial phases had the same pass or fail result in each of these comparisons. The uncertainty screen did not trigger. The presence of flexibility mattered more than knowing which of the two simulated flex frequencies applied.

| Uncertainty at an 11-read return | Best minimum mm/s | Minimum compatible restitution |
|---|---:|---:|
| Rigid only, both orders | 234 | .770 |
| Flex, two paired orders and frequencies | 348 | .676 |
| Rigid and flex, original order | 252 | .754 |
| Rigid and flex, swapped order | 248 | .758 |
| Flex only, both frequencies at original order | 363 | .664 |
| Flex only, both frequencies at swapped order | 357 | .669 |
| All four CL772 responses | 234 | .770 |

Use the [CL772](../cl772_repeat_capacity/README.md) half-frame window and eight-count second-difference condition throughout. Intersect the constraints for each group before maximizing the shared speed floor. At fixed frequency the center-speed expression is affine in blade gain. Testing rigid and flexible endpoints therefore covers intermediate gain in that local model. Reference histories can differ between rows and starting phases. No controller sees an optimized action.

## Very short flights

With all four responses required simultaneously, the best minimum speed across 6 through 12 reads was 25, 63, 125, 180, 212, 234 and 252 mm/s. At .84, 0, 0, 5, 20, 20, 20 and 20 of the 20 phases reached the required speed. None did at .70. Under the two coupled flexible models alone, the corresponding counts at .70 were 0, 0, 0, 12, 20, 20, 15. Losing height can make it harder to return to the prior flight duration.

[Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) reports side-camera lows at 111 and 303 ms on activation 51, 117 and 389 ms on 52. The 192 and 272 ms differences are near six and eight reads. Both recordings involved a moving paddle and uncertain exposure times. They establish neither a precisely known flight time nor a repeated steady height. Without a synchronized view of the actual blade they cannot identify its flex, impulse or the ball's restitution. The results above neither measure real viability nor justify changing motor limits.

A speed floor is only a necessary part of maintaining a chosen trajectory. Different arms could exceed it by different amounts or reach different positions. Real timing errors, settling, command quantization and stability are outside this analysis. About 5.64 Python CPU seconds.

```sh
python -m scripts.continual.capacity_uncertainty
python -m pytest -q tests/test_capacity_uncertainty.py
```
