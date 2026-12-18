# CL496 · Can table play teach which changes in velocity persist?

[Plan](PROTOCOL.md) · [Learner](../../scripts/continual/optical_persistence.py) · [Scoring](../../scripts/continual/optical_persistence_score.py) · [Evidence](results.json) · [Tests](../../tests/test_optical_persistence.py)

Fit one ridge estimator to all three coordinates of 2,966 public table transitions in CL405. Each component gets a weight between zero and one from the discrepancy against the previous flight estimate, its agreement with earlier changes and displacement, and the overall size of the change. Score against the next camera packet before writing the update. A missing packet clears the unfinished comparison. The estimator assumes a gravity and drag model. Each evaluation starts separately from table memory.

| Mean absolute next velocity error, m/s | CL486 table | CL494 center | CL494 changed |
|---|---:|---:|---:|
| Table then online | .14477 | .15624 | .12609 |
| Table frozen | .14478 | .15626 | .12613 |
| Cold online | .14667 | .15968 | .12889 |
| Raw | .14493 | .15694 | .12658 |
| Half | .20214 | .20372 | .17904 |
| Previous | .26738 | .26452 | .23685 |

Both directional tests passed, including an advantage over raw on each half of the 4,033 table observations. The differences from raw are under 1%. Frames share histories. Errors refer to later optical estimates and include measurement error. Converting each correction into a one-interval displacement changed 61 and 18 hypothetical joint requests on the two drop logs, first at ticks 10 and 30. Raw reproduced every original request. See [CL497](../cl497_visual_transfer/README.md) for actual behavior.

Run `python -m scripts.continual.optical_persistence_score`. The common_optics agent proposed the persistence question. Primary designed the estimator, implemented and scored it. 6.09 CPU seconds.
