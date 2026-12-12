# A 101-return online streak and a stronger fixed controller

**The carried learner reached a [verified 101](VERIFIED.md), median 16 and zero immediate failures.** The fixed correction had the strongest median at 17.5. The online update did not meet the learning criterion. These are 24 complete historical TT595 closing assignments per policy. The TT747 outcomes informed the correction design. This is a development result, with no fresh qualification claims.

| Policy | Median | Total | Zeros | Reached 30 | Best | Compact median | Lateral median |
|---|---:|---:|---:|---:|---:|---:|---:|
| TT553 | 2 | 100 | 8 | 0 | 22 | 4 | 1 |
| TT708 drive | 8 | 221 | 4 | 2 | 33 | 9.5 | 7.5 |
| TT747 rolling | 6.5 | 369 | 4 | 5 | 76 | 23 | 5.5 |
| Frozen correction | 17.5 | 818 | 0 | 6 | 256 | 26 | 7 |
| Reset on arm fault | 15 | 469 | 0 | 4 | 101 | 24.5 | 7 |
| Carry between streaks | 16 | 518 | 0 | 5 | 101 | 24.5 | 9 |

## Which part helped?

The public camera and body signals estimate the height of the incoming ball relative to the moving paddle. The [bounded correction](../tt753_native_allocation/README.md) shifts the paddle down when the arm expects a lower-edge strike. Frozen corrects from a 55 mm downward error. The learner updates a probability distribution over tolerable errors using actual awards and failures. It chooses the correction using the inferred tolerance. See [learning rule, controls and reproduction](METHOD.md).

Carry made 426 updates, 405 from paid shots and 21 from faults. It corrected 23 of 542 approaches. On 15 of its own arrivals its decision differed from the frozen rule. The trajectory diverges after changes in outgoing flight, so subsequent results cannot be paired as if the incoming shots were identical.

The [first different action audit](contrast.json) checks both public inputs through the intervention and actual incoming ball identity. In the eleven games where carry and frozen diverged, carry always skipped a correction. Both choices earned the return ten times. Only frozen earned it once. In six differing games versus reset, both earned five and only reset earned the sixth. The 49 extra total returns versus reset are dominated by one game, 76 versus 28 at index 18. The evidence does not establish faster acquisition across starts. Future updates need to value how the arm's return affects the next shot.

## Physical evidence

TT478 answered 516/518 carried returns (99.61%), 466/469 reset returns and 816/818 frozen returns. Every opponent miss preserved the count. A subsequent serve added zero. All 72 completed streaks ended in arm faults. The carried learner faced 153 left, 235 middle and 154 right arrivals. Receive-line horizontal coordinates ranged from −.340 to +.313 m, heights from .805 to 1.100 m and speeds from 2.75 to 4.85 m/s. Full coverage of the physically reachable region is still unverified.

* [Carried game 0](carry-00.json.gz) scored 101 on one point. [Independent replay](witness-00.json.gz) and [decision audit](verified.json) verified native commands, credit and clearance. Reset started with identical memory and duplicated the same trajectory. The proof is counted once.
* [Frozen game 16](frozen-16.json.gz) scored 166. [Independent replay](fixed-witness-16.json.gz) verified 15,881 commands, 166 physical replies and 127,049 clearance samples with minimum separation 13.84 mm.
* [Frozen game 20](frozen-20.json.gz) reached the original simulator timeout. The identical start rerun with a longer non-scoring clock ceiling ended in a real arm failure after 24,562 commands and 256 returns. The full-course audit checks its action and reward record. It has no separate clearance witness. The online roles played start 20 independently, each scoring 43.

Reported CPU seconds for the retained streams were 991.2 frozen, 506.3 carry and 230.5 reset, excluding setup, the discarded timeout, audits and replay. They reused eight, 15 and 20 complete matching points respectively. The original timed-out job did not retain its CPU time. The independent 101 and 166 witnesses cost another 124.8 and 192.5 CPU seconds.

[Protocol](protocol.json) · [Pilot](pilot.json) · [Complete results](summary.json) · [Actor](../../scripts/experimental/tt754_tolerance_course.py) · [Audit](../../scripts/experimental/tt754_report.py) · [First divergence code](../../scripts/experimental/tt754_contrast.py) · [Slow arrival experiment](../tt755_slow_sight/README.md)
