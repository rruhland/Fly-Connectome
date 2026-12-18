# CL558 · Table joint experience carries to the first simulated drop

[Protocol](PROTOCOL.md) · [Swaps](../../scripts/continual/roll_prior.py) · [Verifier](../../scripts/continual/roll_prior_score.py) · [Evidence](results.json) · [New releases](../cl560_body_retest/README.md)

**A practiced joint inverse was the most reusable part.** It maps desired changes of pose and speed to five continuous joint commands. Compare the table-trained inverse with an empty inverse on the same stationary survey, incoming camera sequence up to the first different command, public arm map, limits and 6 s maximum. Both learn during the drop. Replace the learned object interactions separately with a 5% drive, −.5 steering coefficient and 2× roll response. No previous drop history. These familiar CL555 cases are diagnostic.

| Qualified flights | High − | High + | Shifted − | Shifted + | Total |
|---|---:|---:|---:|---:|---:|
| Practiced body and learned response, both updates | 17 | 14 | 15 | 16 | 62 |
| Empty inverse and learned response, both updates | 6 | 4 | 4 | 6 | 20 |
| Practiced body and simple response, both updates | 17 | 13 | 10 | 13 | 53 |
| Empty inverse and simple response, both updates | 6 | 4 | 4 | 5 | 19 |
| Practiced, learned response, fixed survey, updating inverse | 11 | 18 | 13 | 16 | 58 |
| Practiced, learned response, fixed survey, frozen inverse | 10 | 17 | 10 | 14 | 51 |
| Stationary | 3 | 2 | 2 | 3 | 10 |

Both updates means updating the inverse and correcting roll from optical feedback. The interaction coefficients stay fixed. Practice added 42 with the learned response and 34 with simple coefficients, still +31 and +23 after excluding the best gain. Learned response added nine with the practiced inverse and only one with a fresh inverse. Its independent effect failed the protocol. Empty inverse changed the very first movement at tick 10. Simple response changed it at tick 12. The fully updating policy beat frozen by 11 with one loss of three. Roll updating alone failed the exclusion check vs the fixed survey. With the survey fixed, updating the joint inverse gained on all four. First different commands came at ticks 138, 194, 76 and 82, well after first contact. See the replication before attributing those gains to online learning.

The practiced controller with both updates reached the cap twice. The other two ended on a rim or underside and a drop. Before first impact, encoder separation from stationary was undetectable once, and on another case came only 4.2 ms early. The supplied start pose, assumed interaction structure, speed maintenance and estimated crossing time remain. No height or landing target. No physical claim.

Reproduce with the CL524 environment and CL555 reference files, then run `python -m scripts.continual.native_batch roll_prior 0 1 2 3` and `python -m scripts.continual.roll_prior_score`. Rechecked native outcomes and masked command replay for all 28 recordings. Primary, 376.62 additional CPU seconds including scoring.
