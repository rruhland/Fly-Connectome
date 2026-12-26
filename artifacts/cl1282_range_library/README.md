# CL1282 · Learning individual movements and replaying them elsewhere

[Protocol](PROTOCOL.md) · [Code](../../scripts/continual/range_library.py) · [Results](results.json) · [Tests](../../tests/test_range_policy.py)

Separate three-axis laws acquired powered triples on 10 of 14 starts for both tested arm responses when allowed to optimize and evaluate on the same start. Nearest matching on public approach timing, speed, preparation and current movement recovered zero pairs on other setups. A law for 125316 only reached a pair at home but reached pairs on seven other starts. Training success and similarity alone are poor guides here.

| Selector | CL1272 second / pair / triple | Alternate elbow |
|---|---:|---:|
| Ordinary | 13 / 11 / 0 | 13 / 10 / 0 |
| Own training start | 13 / 13 / 10 | 13 / 13 / 10 |
| Best outside room in hindsight | 13 / 11 / 3 | 13 / 10 / 1 |
| Nearest | 12 / 0 / 0 | 9 / 0 / 0 |
| Training success then nearest | 12 / 0 / 0 | 9 / 0 / 0 |
| Average of three nearest successful | 11 / 2 / 0 | 9 / 0 / 0 |

The alternate actuator is substituted at the saved fork. Each training policy starts from its own CL1279 demonstration. Optimize three sets of 13 coefficients jointly with repeated simulator access, hold pitch at expiry, retain recorded pan and roll and score through contact four. No hidden outcomes in the nearest selectors. The own-start and retrospective best comparisons depend on target outcomes. Neither is a deployment method. No evidence for changing the camera player.

Run `python -m scripts.continual.range_library`. CPU 34.92 seconds.
