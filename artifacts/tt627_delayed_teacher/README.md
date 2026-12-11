# Is a late correction still possible on the hardest arrivals?

Starting the instructor at the first public cue repaired seven of nine faults. Waiting ten more controls repaired three. All three late repairs also worked with earlier guidance. The four extra repairs were 15222, 4126, 10857 and 9487. This meets the preparation gate. It motivates joint teaching over an earlier, longer window.

| TT476 guidance | Corrected | Answered | Next TT553 legal | Searches | CPU s |
|---|---:|---:|---:|---:|---:|
| Ticks 10–19 | 3 | 3 | 3/3 | 18 | 57.0 |
| Ticks 0–19 | 7 | 7 | 5/7 | 36 | 68.7 |

These were all nine TT626 arrivals where no isolated late direction worked at all three doses. They were prior failures, so this test cannot measure regressions. The earlier teacher had more search opportunities. Timing, previous preparations and compute all differ. A clock-zero search found no immediately legal trajectory on three of the four additional repairs but supplied an initial preparation anyway. Tracking the later opportunity is important even when immediate search has no answer.

On 12478 even four instructor decisions produced no nominally legal option. On 9584 the instructor found legal candidates at the last three decisions and still lost the physical shot. These training-only comparisons replayed the exact TT553 approach before intervention, checked the incoming fingerprint and ran the native opponent through the following return when available. The planning teacher cannot qualify for the direct-control milestone.

[Protocol](protocol.json) · [Results](summary.json) · [Comparison](../../scripts/experimental/tt627_delayed_teacher.py) · [Audit](../../scripts/experimental/tt627_report.py)

```bash
for i in 0 1 2; do python -m scripts.experimental.tt627_delayed_teacher "$i" & done
wait
python -m scripts.experimental.tt627_report
```
