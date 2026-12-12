# Starting earlier helped on one panel only

Try the same 40 [TT1601](../tt1601_warning_practice/README.md) parameter choices on every arrival. Count faults with at least one legal option on the original physical approach. This measures what a teacher could find, with no assertion that the player knows how to pick it.

| Panel | Original faults | Start immediately | Catch up at +6 | Recompute at +6 | Any of three |
|---|---:|---:|---:|---:|---:|
| Mixed TT1430 | 36 | 12 | 12 | 13 | 18 |
| Later TT1605 | 12 | 5 | 4 | 1 | 5 |

Starting immediately uses the initial public estimate of flight and the whole two-stage motion. Catch-up lets the ordinary controller run for six ticks, then tracks the original reference schedule from the actual new arm reference. Recomputing discards that schedule and uses the current camera packet to choose timing and pan for the same movement parameters. Thus catch-up isolates loss of preparation without changing the desired sequence. The two later approaches have identical history to +6.

The predicted advantage of early control on both panels failed. On TT1605, four of five early recoveries were also possible by keeping the schedule at +6. Only one had any success after recomputing. This suggests keeping an early movement intent and using corrections selective enough to preserve timing. The mixed result cautions against applying this to all shots. The overlap counts allow a different parameter choice for each timing condition.

[TT1607](../tt1607_repeated_cuts/summary.json) captured both original stages for all 23 earned TT1605 ordinary approaches. All 46 original checks matched. The experiment checked the ordinary award at both steps on both panels. TT1430 recomputed +6 outcomes come from TT1601. No TT1550 source launch entered the test.

[Protocol](protocol.json) · [Outcome matrices](summary.json) · [Runner](../../scripts/experimental/tt1608_first_motion.py)
