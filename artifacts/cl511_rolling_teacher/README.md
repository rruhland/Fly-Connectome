# CL511 · What could the arm do at the actual decision?

[Plan](PROTOCOL.md) · [Search](../../scripts/continual/rolling_teacher.py) · [Audit](../../scripts/continual/rolling_teacher_score.py) · [Results](results.json) · [Tests](../../tests/test_rolling_teacher.py)

We checked contact and legal landing side against the original history at all 93 [CL510](../cl510_rolling_cuts/README.md) decisions. Of 69 original wins, 64 also won with the initial ball 1 mm higher and lower. We call a fixed command sequence that wins all three trials stable here. [CL514](../cl514_phase_cost/README.md) quantifies the unexpectedly large variation at the paddle.

At every terminal fault, an offline teacher tried smooth changes to the recorded five-joint rates at four times in the movement. Each round tested 32 movements at four scales. The six best by stability, then legality, then estimated error toward a playable flight updated the sampling distribution. Stop after two stable solutions or four rounds. The teacher uses simulator state, outcomes and the recorded sequence including any later revision. Only the public rate limits constrain the search. Neither access time is a deployable policy.

| Terminal shots | Cases | Any legal at original height | Stable in first round | Stable at end | Multiple stable |
|---|---:|---:|---:|---:|---:|
| Original cue | 24 | 17 | 7 | 9 | 7 |
| Hit the paddle originally | 19 | 17 | 7 | 9 | 7 |
| Missed the paddle | 5 | 0 | 0 | 0 | 0 |
| CL501 warning | 8 | 5 | 2 | 3 | 2 |
| Eligible for early access, original cue | 19 | 14 | 5 | 6 | 4 |
| Same 19, eight cycles earlier | 19 | 14 | 4 | 6 | 6 |

Earlier access added 9978 and lost 11479. The reliable gains required to pursue earlier execution were absent. The ordinary search qualified for [one transfer test](../cl512_single_lesson/README.md). Adding exactly one hypothetical return to each solved game leaves the development median at three. This calculation ignores all subsequent play. No demonstration here establishes a higher live median or proves a failed shot physically impossible.

Use CL510 settings. Run `python -m scripts.continual.native_batch rolling_teacher 0 1 2 3` then `python -m scripts.continual.rolling_teacher_score`. Primary, 6,037 branches, 142.49 worker CPU seconds in 58.03 seconds elapsed.
