# CL1490 · Accurate orientation alone did not improve bouncing

[Protocol](PROTOCOL.md) · [Mapping](../../scripts/continual/same_handle.py) · [Scoring](../../scripts/continual/pitch_bridge_score.py) · [Results](results.json) · [Tests](../../tests/test_impact_frame.py)

Resolve the mismatch from [CL1489](../cl1489_pitch_bridge/README.md) by negating the table pitch when constructing the desk world. Independently negate the estimate before feeding the existing controller. Keep the compensating motion convention untouched. For each installation compare the two face normals projected onto their respective center-to-handle axes to within 1e−12. Include a control which deliberately reverses only the inferred angle in this same world.

Use the [shared design and audit](../cl1489_pitch_bridge/README.md) with the same practiced player. All offers activated. A powered hit requires a subsequent upward strike over 50 mm/s and 45 mm rise. Pairs give consecutive powered hits on the first and second offers of each setup.

| Estimate | Initial mean absolute error | Four pairs | First + second | Total |
|---|---:|---|---:|---:|
| Wrist | .806° | 1/0, 0/0, 2/2, 0/0 | 3 + 2 | 5 |
| Table median | .202° | 1/0, 0/0, 1/3, 0/0 | 2 + 3 | 5 |
| Median sign × 3° | 1.063° | 1/0, 0/0, 1/3, 0/0 | 2 + 3 | 5 |
| First table attempt | 1.095° | 1/0, 0/0, 1/3, 0/0 | 2 + 3 | 5 |
| Reversed table | 5.81° | 4/1, 0/1, 2/1, 0/0 | 6 + 3 | 9 |

**Reject promotion.** Table knowledge improved initial angle accuracy fourfold. It displaced one hit on the first drop, gained one on the second and matched both simpler table controls. Three of eight drops reached one for either wrist or table. Two reached two with wrist, one with table. Only table among those two players reached three. Thresholds 35–55 mm gave the same totals. Over 4.667 common seconds, measured reversals / rapid reversals / mean jerk per speed were 62 / 3 / 520 wrist, 62 / 2 / 525 table and 60 / 3 / 532 reversed. Counts are small and histories diverge after activation.

Four hits with the wrong angle came from a single first release. [CL1491](../cl1491_spin_pair/README.md) changes just one unobserved launch component to challenge that result. These are development simulations of changing setups. No estimate of new skill acquisition, real deployment or the contribution of online updates.

Regenerate in a disposable checkout with this study's generated files absent and previous evidence in place, one numerical thread per job. CPU 267.30 s.

```sh
python -m scripts.continual.native_batch same_handle 0 1 2 3
python -m scripts.continual.pitch_bridge_score 1490
```
