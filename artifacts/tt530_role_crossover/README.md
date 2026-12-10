# What made the 39-return game possible?

The SO-101 produced **one, six, one, or 39 legal returns on the same original serve**, depending on when it used the direct joint correction. An unchanged opening followed by corrected later shots gave one return. A corrected opening followed by ordinary motion gave six. Keeping the correction available on both produced the 39. The arm's opening movement changed what the opponent sent back, and its later movements mattered on those new incoming balls. The frozen controller had no weight updates during these games.

| 24 previously recorded starts | Total | Median | Zero | Best | Returns on the record serve |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original TT503 | 109 | 2.5 | 1 | 26 | 1 |
| Correct every eligible approach | 113 | 2 | 4 | 39 | 39 |
| Correct first eligible approach only | 98 | 3.5 | 4 | 12 | 6 |
| Keep original opening, correct later approaches | 100 | 3.5 | 1 | 12 | 1 |

The fourth controller improved nine complete streaks and shortened seven compared with TT503. It preserved the signed controls and native event sequence through the first opening outcome on all 24 starts. It qualified for 24 new full streaks under the predeclared rule. The controller identified a first eligible approach from the public visual history of each new point. All joint limits, camera feedback, far-side physics and score-carry rules were unchanged.

## New complete-game test

| 24 newly registered starts | Total | Median | Zero | Best | Actual opponent replies |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original TT503 | 98 | 2.5 | 3 | 14 | 97/98 |
| Keep original opening, correct later approaches | 81 | 2 | 3 | 8 | 81/81 |

Eight streaks lengthened, seven shortened and nine tied. Two 12-return regressions offset most gains. All 24 openings again reproduced the original signed controls and referee outcomes through a legally landed return or a lost playable opening. The observed protection is exact on these 48 starts. Extending an opening guarantee to later play remains a separate problem. The later-only controller does not replace TT503.

The largest fresh improvement and regression were selected for independent signed-command replay, as were both mixed schedules on the old record game. Every original action hash, event hash, placement hash, official carry and clearance check passed. The two crossovers on the record game induced different later opponent replies; their later balls cannot be treated as identical incoming opportunities. No human teacher, simulator state, stroke planner or episode ID was supplied to the learned near arm.

[Full development games](results.json) · [New-game scores](fresh/results.json) · [Signed opening comparison](opening-parity.json) · [Native replay](signed-reissue.json)

## Independent opponent check

Across 116 distinct earlier test starts using the same retained near arm, the physical TT478 opponent answered **601 of 607 legal shots (99.01%; six misses)**. Its 95% interval was 98.15–99.80% when resampling full streaks within cohort and width; the per-shot Wilson interval was 97.86–99.55%. It answered 394/395 compact and 207/212 lateral shots. The observed overall rate meets the target, while the lateral sample has a lower rate. The audit checked the actual continuously generated placement requests, near and far contacts, scoring and win carry. The 24 new test starts in the table above are reported separately. [Opponent ledger and provenance](opponent-ledger.json)
