# CL503 · Separate drag from gravity before transfer

[Plan](PROTOCOL.md) · [Learner](../../scripts/continual/force_partition.py) · [Audit](../../scripts/continual/fall_memory_score.py) · [Evidence](results.json) · [Tests](../../tests/test_fall_memory.py)

Fit observed acceleration to a constant vertical term and a term opposite the velocity, proportional to squared speed. Use all three axes of the second difference from five public positions. Weight by recent motion energy and decrease the influence of large residuals. Carry the vertical intercept into the existing quadratic flight model. Preserve the table fit's relative precision with an initial vertical weight of eight. Pooled drops the drag term. Cold starts empty. These labels refer only to acceleration memory. The inverse motor is always table-trained and updating.

CL405 yielded −9.801 m/s² and a drag coefficient of .142 per meter vs −9.457 with the pooled model. **The table tracker itself has access to assumed physics.** Use [CL504](../cl504_unfiltered_field/README.md) for the independent camera fit. On the four fixed CL500 online recordings the new estimates ended at −9.55, −9.43, −9.47 and −9.80 m/s², compared with three near zero under [CL500](../cl500_fall_memory/README.md). The motion weighting and the change in fitting method both contribute possible explanations.

| Active flights | Center | Changed | High | Shifted | Sum |
|---|---:|---:|---:|---:|---:|
| Supplied | 8 | 3 | 5 | 9 | 25 |
| Table then online | 6 | 6 | 8 | 7 | 27 |
| Frozen | 6 | 5 | 5 | 6 | 22 |
| Cold | 6 | 6 | 6 | 8 | 26 |
| Pooled online | 7 | 3 | 7 | 6 | 23 |

Updates beat frozen in aggregate by five and by two after removing the best gain. Warm online beat pooled by four but lost its one-flight advantage over cold when the best gain was removed. It lost two on both center and shifted vs supplied. Both promotion tests failed. First cold estimates on one window ranged from −53.4 to −15.2 m/s² because the two parameters can be poorly identified during an initial descent. No live deployment. Keep the motor comparison unchanged and stop tuning the acceleration model.

Use CL500 settings, `python -m scripts.continual.native_batch force_partition 0 1 2 3` then `python -m scripts.continual.fall_memory_score --partition`. Primary, 355.79 worker CPU seconds and 115.47 seconds elapsed.
