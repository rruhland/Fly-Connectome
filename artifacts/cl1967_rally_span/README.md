# CL1967 · The opponent changes pace more convincingly than spin

The 130 physical rally replies in [CL1790 original](../cl1790_fresh_effort/README.md) leave the racket at median **5.17 m/s**, close to 5.46 m/s for the corresponding direction in the public recordings. Their median spin is **16.0 vs 55.3 rad/s**, their lateral speed **.39 vs .78 m/s**. Half the recorded incoming shots exceed even the largest spin seen in these later returns (53.1 rad/s). A source of wider variation in spin and lateral travel is needed before making a claim of play against a human-like distribution. Keep the existing reactive benchmark as a stable comparison.

[Protocol](PROTOCOL.md) · [Quantiles and coverage](summary.json) · [Scorer](../../scripts/continual/rally_span.py) · [Tests](../../tests/test_rally_span.py) · [Checksums](files.sha256)

| After separation | N | Speed m/s | Spin rad/s | Absolute lateral speed m/s |
|---|---:|---:|---:|---:|
| Public incoming | 11,999 | 4.19 / 5.46 / 7.09 | 23 / 55 / 90 | .13 / .78 / 1.90 |
| Rival first playable | 24 | 5.58 / 5.96 / 6.43 | 17 / 63 / 93 | .13 / .57 / 1.53 |
| Rival later replies | 130 | 4.42 / 5.17 / 6.48 | 7 / 16 / 32 | .09 / .39 / .83 |
| Public outgoing | 1,089 | 4.71 / 6.07 / 7.73 | 21 / 45 / 89 | .22 / 1.00 / 2.01 |
| Arm including failed contacts | 142 | 4.32 / 5.00 / 5.29 | 16 / 30 / 48 | .04 / .22 / .56 |

Values are 10th percentile, median and 90th percentile. Take the first post-contact separation at the racket, excluding table contact, and subtract .76 m for table height. Median rival strike width from center was .06 m on later returns vs .26 m in the public incoming reference. The width here is measured at opponent contact. The ball continues moving sideways before the arm receives it. A descriptive joint comparison required a simulated shot within .5 m/s speed, 12 rad/s spin and .35 m/s absolute lateral speed of a reference shot. Of 11,869 incoming states outside a fixed 130-shot sample, 36.1% matched at least one later rival reply. With 130 sampled recordings as the examples, 80.1% matched. Tolerances are diagnostic, and the 130 simulated replies depend on the arm's actions. No assertion of human ability, reachable fractions, ordering or generalization.

## Reference and reproduction

D'Ambrosio et al., [Achieving Human Level Competitive Robot Table Tennis](https://arxiv.org/abs/2408.03906), ICRA 2025. Source [Google DeepMind, initial ball states](https://github.com/google-deepmind/competitive_robot_table_tennis/tree/54cf18e41a8f134d98ad38710001ed50aabb8ebc), © 2025 Google LLC, data [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Reported aggregates calculated here from rallies.json. Use the 13,088 human and robot strikes, split by sign of longitudinal velocity. There are no player labels for this analysis. These samples are also the source of the court launch pool. All 28 CL1790 point launches (27 unique) matched their source after a half-turn about the vertical into launching orientation. This reference is not independent of opening practice. There is no ordering or guarantee that this particular body could reach every shot.

Use the recorded [CL1725 environment](../cl1725_preparation_effect/README.md). Keep the protocol and run with summary absent in a separate copy. The optional path argument accepts the published rallies.json with the pinned digest.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.continual.rally_span /workspace/.cache/tt-data/deepmind-54cf18e-rallies.json
.venv/bin/python -m pytest -q tests/test_rally_span.py
```
