# CL462 · Faster adaptation helped only on the changed drop

[Plan](PROTOCOL.md) · [Study](../../scripts/continual/local_inverse.py) · [Audit](../../scripts/continual/local_inverse_score.py) · [Results](results.json) · [Tests](../../tests/test_continual_tool_transfer.py)

Use [CL460](../cl460_six_seconds/README.md) with a temporary motor initialized at the same fitted table coefficients. Scaled reduces prior weight to 5,120 equivalent labels and retains table correlations. Diagonal starts with the regularizer used by a fresh inverse, centered on the acquired solution. Both continue updating from every public measurement and intended action. Both leave CL448 on disk untouched.

| Method | Center flights | Combined flights | First different write vs frozen, ticks | Peak °/s over 50 ms | Maximum displacement mm |
|---|---:|---:|---|---|---|
| CL460 online | 8 | 3 | 152 / none | 14.7 / 13.9 | 90 / 84 |
| Scaled | 6 | 3 | 30 / 16 | 12.7 / 10.7 | 85 / 47 |
| Diagonal | 7 | 6 | 78 / 16 | 30.0 / 27.3 | 78 / 89 |

**Neither passes.** The diagonal readout on the changed release exceeded stationary 3, frozen 3, cold 4 and assisted 5. That gain cost one prior flight on center. It also more than doubled peak speed there. Scaled changed commands earlier without improving either result. The four trials ended before six seconds. No clearance flags. No real-time guarantee. Stop unconditional changes of prior strength. A new comparison would need independent evidence about the current actuator response to justify choosing how much to adapt before seeing the outcome. Saving the old file alone gives no evidence of retained table skill.

Use [CL449 setup](../cl449_async_views/README.md) and `python -m scripts.continual.native_batch local_inverse 0 1` followed by `python -m scripts.continual.local_inverse_score`. Primary, 85.40 CPU seconds.
