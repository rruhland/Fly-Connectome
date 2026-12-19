# CL606 · Lose the first pair of camera frames

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/late_range.py) · [Verifier](../../scripts/continual/late_range_score.py) · [Evidence](results.json) · [Tests](../../tests/test_range_memory.py)

Skipped the first pair, retaining the original exposure schedule and watchdog. The fitted estimate used bearing changes to infer vertical speed at first sight. All first motion proposals moved from tick 10 to 12, 200 ms after release.

| Method | A | B | C | D | Detectable motion before impact |
|---|---:|---:|---:|---:|---:|
| Apparent size | 14 | 4 | 7 | 3 | 3/4 |
| Projection | 12 | 8 | 14 | 8 | 2/4 |
| Fitted vertical motion | 9 | 7 | 15 | 6 | 2/4 |

The projected estimate beat raw by two on the first rig and twelve on the second, retaining seven without the largest gain. Its time in play was 4.35, 2.93, 5.83 and 3.15 s. Only A and C showed a two-count encoder change against the stationary recording before the earlier impact, by 2.08 and 8.33 ms. The fitted estimate failed the control comparisons. Early apparent-size estimates also scored much better here than with the first frame available. Losing an observation shifts both movement timing and the optical data. This result offers no basis to withhold usable images on purpose or assume movement is timely. Use [CL524 settings](../cl524_wrist_exchange/README.md).

Run `python -m scripts.continual.native_batch late_range 0 1 2 3`, then `python -m scripts.continual.late_range_score`. Primary implemented and verified this study. Reported CPU seconds were 372.73.
