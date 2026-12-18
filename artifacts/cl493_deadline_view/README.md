# CL493 · The cost of dropping a late wrist image

[Plan](PROTOCOL.md) · [Player](../../scripts/continual/deadline_view.py) · [Reissue](../../scripts/continual/deadline_view_score.py) · [Evidence](results.json)

Repeat the six-second [CL460](../cl460_six_seconds/README.md) first drops with unchanged motor and calibrated views. Keep both images when their scheduled detections fit within 50 ms. Otherwise substitute monocular apparent size on the outside image. This is an active native test using 25–35 ms virtual camera delivery, 2.25 ms per detection and .5 ms geometry. Later arrival of the skipped wrist exposure permits its use as the previous ray on the next pair. No supplied bounce target or prior drops.

| Consecutive flights | Center | Combined change |
|---|---:|---:|
| Table motor updating | 5 | 1 |
| Table motor frozen | 5 | 1 |
| Cold inverse updating | 4 | 1 |
| Prior dual-view updating | 8 | 3 |
| Stationary reference | 3 | 3 |
| Assisted reference | 3 | 5 |

**Reject this fallback.** Late wrist images affected 45/83 and 11/22 observation opportunities online. Only 28 and five positions used both views. All six active tapes passed native reissue. Center online and frozen issued identical actions, while changed diverged at tick 28. Peak measured 50 ms speeds online were 8.1 and 30.7°/s. There was no clear benefit from ongoing updates or from earlier table practice on both. The optical track never expired by CL490 age rules during active trials. Freshness alone cannot verify accuracy. The reference players were scored on CL460 schedules. The current six trials have simulated latency and no real watchdog.

Use CL460 settings and run `python -m scripts.continual.native_batch deadline_view 0 1` then `python -m scripts.continual.deadline_view_score`. Primary, 56.38 worker CPU seconds in 70.04 seconds elapsed.
