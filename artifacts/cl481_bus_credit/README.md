# CL481 · Learning from the reference that was sent

[Plan](PROTOCOL.md) · [Controller](../../scripts/continual/bus_credit.py) · [Checks](../../scripts/continual/bus_credit_score.py) · [Scores](results.json)

The first wrist adjustment issues a real command while the original inverse records zero intended motion. At the next 30 Hz sample, reconstruct two previous 60 Hz transitions and immediately share the fitted coefficients with the acting motor. Keep independent states so teaching never resets the controller. Compare splitting a write equally across those transitions with applying it all at once. The latter uses either the last reading or a midpoint interpolated after the next measurement arrives.

| Inverse updates | High kept | High replaced | Shifted kept | Shifted replaced |
|---|---:|---:|---:|---:|
| Spread with midpoint | 7 | 6 | 6 | 3 |
| Literal with held reading | 7 | 7 | 5 | 3 |
| Literal with midpoint | 7 | 6 | 6 | 3 |
| Original intent | 8 | 5 | 5 | 3 |
| Frozen | 7 | 6 | 6 | 3 |

All three new methods tied frozen at 22 total flights. Spread first changed commands against frozen at ticks 138 and 134 on the kept tools. On both changed tools the commands stayed identical. The actual learning signal reached the fit but rarely affected the early motor choices. Stop this approach. The best literal replacement score also cost a flight on a kept tool.

[CL479](../cl479_tool_identity/README.md) settings, matched releases, controls and reissue. Run `python -m scripts.continual.native_batch bus_credit 0 1 2 3` then `python -m scripts.continual.bus_credit_score`. Primary, 232.27 worker CPU seconds.
