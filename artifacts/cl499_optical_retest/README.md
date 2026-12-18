# CL499 · The frozen optical advantage failed on fresh releases

[Plan](PROTOCOL.md) · [Releases and simulation](../../scripts/continual/optical_retest.py) · [Scoring](../../scripts/continual/optical_retest_score.py) · [Evidence](results.json)

Change release position and sideways speed, paddle mass, actuator delay and gain, damping, friction, ball mass and drag together. Use the high and shifted cameras in turn. Keep the same motor memory for every active trial and no bounce practice across releases. Independently reissue commands and check that inputs match before divergence. Optical updates changed the first command relative to frozen at ticks 80 and 84.

| Qualified flights | High view | Shifted view |
|---|---:|---:|
| Frozen table optics | 3 | 6 |
| Table then online optics | 3 | 6 |
| Cold online optics | 4 | 6 |
| Raw | 5 | 9 |
| Stationary | 3 | 3 |

The two screens failed. Keep raw. [CL497](../cl497_visual_transfer/README.md) favored frozen by five flights in total and these new releases reverse that by five. The small improvement in predicting future readings did not reliably transfer into control. The fresh comparison isolates optics. All active arms share a table-trained updating inverse. No claim about its advantage over cold inverse learning follows from this comparison. These two six-second simulations use registered cameras, a structured stance and assumed physics. No conclusion about physical success or safety.

Use [CL449 settings](../cl449_async_views/README.md), `python -m scripts.continual.native_batch optical_retest 0 1` then `python -m scripts.continual.optical_retest_score`. Primary, 176.92 worker CPU seconds in 104.78 seconds elapsed.
