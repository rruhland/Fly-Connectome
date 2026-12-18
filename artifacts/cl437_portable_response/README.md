# CL437 · Test the scope of a learned drive response

[Plan](PROTOCOL.md) · [Observer](../../scripts/continual/portable_response.py) · [Analysis](../../scripts/continual/portable_response_score.py) · [Results](results.json)

Fit nine lag coefficients from reference increments to encoder changes in sixteen table games, separately for each joint or pooled. At every new encoder sample compare those two predictions and a fresh recursive least squares fit to the observed displacement since the previous sample. Average the three predictions with inverse recent squared errors, separately for each joint or for the whole arm. Only then update the fresh fit. Unread measurements from the four CL435 online logs stay hidden from the observer. The evaluator rounds them to the same encoder grid for grading. No task labels.

| Mean absolute error in degrees, equal weight per case | Hold | Instant | Table | Pooled | Fresh | Joint mixture | Whole mixture | Rotated joint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hidden ticks | .0919 | .1107 | .0804 | .0848 | .0639 | .0607 | .0605 | .0883 |
| First five hidden | .0167 | .0141 | .0172 | .0173 | .0167 | .0171 | .0171 | .0174 |
| At exchange before write | .1808 | .0714 | .1321 | .1398 | .0610 | .0720 | .0738 | .1434 |

**Advance to a control test only.** The whole-arm mixture reduced hidden error 34% vs hold and improved each case. Removing the best case erased the gain over fresh. No consistent early advantage, no benefit of weighting each joint separately. In this setup the score at exchange times could favor a different component than the score at missing times. Results are on the same two release types repeated at different intervals. See [CL438](../cl438_response_drop/README.md).

Run `python -m scripts.continual.portable_response_score`. Primary, 0.16 CPU seconds.
