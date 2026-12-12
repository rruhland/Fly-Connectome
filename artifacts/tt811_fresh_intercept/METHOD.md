# Prospective evaluation of the intercept response

The primary is the online TT806 player with the warm clock after 72 earlier games. The final 24 of those were TT806 on the historical TT786 deck. Those games replaced the original TT786 branch for initialization. They were not added to it. Initial update counts are 2,623 wins and 72 faults. The motor is fixed for the panel. Within and across points the clock learns from successes and misses whenever it has a later public timing observation.

The [protocol](protocol.json) preassigns 24 assessment launches and 16 reserve serves. The allocator scanned 2,203 records for exclusions. The protocol SHA-256 before play was `b7a7cd1afe45cc04bb7fda5a3aa3d0a9805ee89bb06eec4b60f2624e8de74ae5`. All primary starts run live and in order. No roster replacement, score cap or exclusion of failed arrivals. Physical TT478 misses keep the count, serves add zero, and only arm failure ends a streak.

| Role | Movement | Timing |
|---|---|---|
| carry | TT806 | Warm, updates throughout |
| cold | TT806 | Empty, updates throughout |
| reset | TT806 | Empty at each new streak |
| locked | TT806 | Warm, no updates |
| gated | TT806 | Fixed TT768 trigger |
| prior | TT788 | Same warm state as carry and same update rule |
| stock | TT553 | Earlier benchmark |

Use the [runner](../../scripts/experimental/tt811_fresh_intercept.py) with a free native worker slot from 0 to 3. The optional follow flag makes a control wait for each primary record. Each stored game resumes by hash. Apply the [audit](../../scripts/experimental/tt811_audit.py) after all roles complete. A role and a completed count can instead be supplied for a partial audit.

```bash
m=scripts.experimental.tt811_fresh_intercept
python -m "$m" carry 0 &
python -m "$m" stock 1 &
python -m "$m" prior 2 follow &
(for r in cold reset locked gated; do python -m "$m" "$r" 3 follow || exit 1; done) &
wait
python -m scripts.experimental.tt811_audit
```
