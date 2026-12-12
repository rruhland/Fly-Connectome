# Online play after learning when to switch movements

Run `python -m scripts.experimental.tt865_return_transfer 0` through worker 3, then `report`. [Design](protocol.json) · [Records](summary.json)

Four blocks of eight historical starts in order, TT775, TT783, TT786 and TT811 indices 8 through 15. Each block continues timing and movement selection from the same TT861 endpoint. Excludes the TT848 pilot. Earlier scores and some stroke-level diagnostics were known. TT806 uses its own recorded prior. This comparison measures the whole learner and cannot attribute gains solely to online updates. 29 full live games and three identical archived command sequences checked for reuse. About 2,482 worker CPU seconds.

| 32 complete streaks | Median | Compact | Lateral | Reached 30 | Immediate | Legal | Replies |
|---|---:|---:|---:|---:|---:|---:|---:|
| TT806 | 20.5 | 38 | 15 | 12 | 1 | 981 | 979 |
| TT859 after TT861 | 31.5 | 76.5 | 20 | 17 | 1 | 1,736 | 1,728 |

The improved learner passed the historical release gate. TT478 returned 99.54%. Compact improvements contribute heavily and the lone missed opening persists. Proceed to the [fresh panel](../tt872_fresh_competence/METHOD.md) from the same common endpoint without using any TT865 outcomes in its memory.
