# How early does the arm know it needs another movement?

On 28 distinct starts, a second consecutive weak search flagged 22 of the 24 actual missed returns. Waiting for a third flagged the same 22 and exposed eight previously successful returns to intervention, down from 30. The median time left before actual contact also fell from 244 ms to 129 ms on balls the arm touched.

| Decision available during play | Untouched misses flagged (of 13) | Touched faults flagged (of 11) | Successful returns flagged (of 202) | Median time to actual contact among flagged balls with a touch |
| --- | ---: | ---: | ---: | ---: |
| First search is weak | 12 | 10 | 100 | 342 ms |
| First two searches are weak | 12 | 10 | 30 | 244 ms |
| First three searches are weak | 12 | 10 | 8 | 129 ms |
| Still weak at first visually observed bounce | 12 | 10 | 53 | 279 ms |

A weak search means that the camera-driven controller did not select a joint movement that its own model predicted would work in both forecast conditions. The tests use the first recorded search on the incoming flight and allow at most six control ticks between consecutive searches. The true far strike and eventual near contact delimit each flight for this retrospective measurement. A deployed trigger must reset from public observations. Time to contact is an evaluator measurement and is unavailable for untouched misses. The counts concern the same 226 offers and cannot be added together.

The checkpoint is identical and frozen throughout the eight original-direction TT296 starts and the twenty opposite-end TT307 starts. All 28 assigned starts stay in the roster, including those for which the opponent could not supply an opening. All 226 deliveries and 24 learner misses are included. Four of the eight successful returns still flagged at the third decision subsequently acquired a strong plan. A reversible preparation after the second search and a later commitment are worth testing against those already-successful controls. This analysis has not evaluated such a controller.

[Per-offer optical decisions and outcomes](results.json) · [Source](../../scripts/experimental/tt321_early_opportunities.py)
