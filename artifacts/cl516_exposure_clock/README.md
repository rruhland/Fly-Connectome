# CL516 · Date the ball sighting at the camera exposure

[Plan](PROTOCOL.md) · [Adapter](../../scripts/continual/exposure_clock.py) · [Reissue and measurement](../../scripts/continual/exposure_clock_score.py) · [Evidence](results.json) · [Tests](../../tests/test_rebound_authority.py)

In [CL494](../cl494_deferred_read/README.md), the internal clock on the first useful three-point fit says tick 9 when processing the outside view exposed at tick 6. The physical write is at tick 10. The old flight extrapolation therefore added 50 ms to its absolute contact forecast. Date the observations at exposure and leave all control, image availability, paired sightlines and actual write timing unchanged. With real timestamps use [CL519](../cl519_guarded_exposure/README.md), since subtracting three ticks only works for this specific simulator schedule.

| Qualified flights | High ++ | −+ | +− | −− | Shifted ++ | −+ | +− | −− | Sum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original [CL508](../cl508_diagonal/README.md) | 4 | 5 | 11 | 6 | 4 | 6 | 7 | 5 | 48 |
| Exposure clock | 19 | 11* | 6 | 21* | 8 | 18* | 7 | 10 | 100 |

Asterisks indicate a six-second cutoff. These are independent simulated first drops from table experience. Across the eight familiar cases six gained, one tied and one lost five. The pooled gain remains 37 excluding the best paired improvement. First timing errors changed from 39–46 ms late to 2–9 ms early against each arm's own contact. The first changed write was tick 10 throughout. Both clocks updated the same table prior during each new drop. This demonstrates a timestamp correction. See [CL517](../cl517_clock_transfer/README.md) for learning comparisons. All 2,379 rendered simulation ticks missed real time. No powered access.

Use CL505 settings and private profile. Run `python -m scripts.continual.native_batch exposure_clock 0 1 2 3`, repeat with slots 4–7, then `python -m scripts.continual.exposure_clock_score`. Independent clock diagnosis and initial reissue by bounce_debias, controlled implementation and verification by primary. 281.06 worker CPU seconds in 77.38 plus 61.25 seconds elapsed.
