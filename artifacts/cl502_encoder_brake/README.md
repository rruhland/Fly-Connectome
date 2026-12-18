# CL502 · Testing whether the wrist can reverse earlier

[Plan](PROTOCOL.md) · [Correction](../../scripts/continual/encoder_brake.py) · [Audit](../../scripts/continual/rate_overflow_score.py) · [Evidence](results.json) · [Tests](../../tests/test_fall_memory.py)

The table_failure_map review found that the wrist was still moving downward on four CL486 high misses despite an upward command. Use the median of four measured joint increments at mid-movement to project the joint position at the original arrival time. Reduce the excess of the requested position beyond that estimate on flagged axes where a reversal is intended. Test a second version anticipating two cycles of the intended terminal rate. Compare with using commanded speed, applying the opposite correction and leaving the original alone.

Only two of 77 offers in A and one of 84 in B had any altered commands across the alternatives. The combination of a predicted excess and a reversal was uncommon. Verify that every preceding action is identical before using the new joint reading. The exit vertical velocity changed by under .03 m/s on each affected offer. All variants tied 53 legal and 49 stable on A and 60 legal and 56 stable on B. No new wins, no displaced wins and no new median. Stop these corrections. A better test needs genuinely different feasible movements for rare arrivals.

Use CL467 settings and run `python -m scripts.continual.native_batch encoder_brake 0 1 2 3` then `python -m scripts.continual.rate_overflow_score --braking`. Primary, 392 native branches, 77.42 worker CPU seconds and 40.65 elapsed.
