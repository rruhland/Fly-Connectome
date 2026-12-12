# Do separate joint limits preserve correction authority?

**Six faults repaired and all 12 original successes retained.** Bounded allocation passed on the 23 flagged TT708 arrivals. It kept every globally scaled win and added two. These native interventions used the same incoming ball and starting arm state each time. All 92 command tapes were independently reissued from saved state through the current legal return or arm fault. The total cost was 225.6 worker CPU seconds.

| Direct correction | Legal / 23 | Gained | Spoiled | Median ball center lift | Median contact point lift |
|---|---:|---:|---:|---:|---:|
| Unchanged | 12 | 0 | 0 | — | — |
| Global scaling | 16 | 4 | 0 | 3.35 mm | 2.31 mm |
| Bounded allocation | 18 | 6 | 0 | 9.82 mm | 7.36 mm |
| Bounded at matched norm | 17 | 5 | 0 | 7.46 mm | 3.55 mm |

Height comparisons use the 21 approaches with paired contacts, measured relative to the racket center on the first actual contact. Two out of three flagged openings were successful in every condition. This does not establish fewer immediate failures. Native geometry enters the audit only. The rule uses [TT752](../tt752_bounded_response/README.md)'s direct learned motor response and the public optical forecast at cue +10. An award does not establish that the subsequent physical reply is manageable.

[TT754](../tt754_tolerance_course/README.md) tests whether actual online outcomes can teach when this corrective action is needed. [Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt753_native_allocation.py)

```bash
m=scripts.experimental.tt753_native_allocation
for i in 0 1 2 3; do python -m "$m" "$i" & done
wait
python -m "$m" report
```
