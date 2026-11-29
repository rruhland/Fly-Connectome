# What predicts whether a rally will last?

We fitted a small nonlinear regression without backpropagation on 1,429 scored shots from 224 earlier games. We tested it on 529 scored shots from 96 distinct, later release recordings. It sees the ball's achieved position and velocity just after it separates from the scoring paddle. The evaluator supplies these physical measurements. The task is to predict whether the arm will earn another one, three or five returns from that point.

| Outcome on later games | Observed rate in lowest predicted fifth | Highest predicted fifth | Rank AUC |
| --- | ---: | ---: | ---: |
| One more own return | 64.8% | 94.3% | 0.763 |
| Three more | 51.4% | 76.2% | 0.593 |
| Five more | 41.9% | 53.3% | 0.559 |

Using the number of preceding hits alone gave AUC 0.493, 0.474 and 0.481. Adding physical spin and one previous stroke to the flight model also hurt on these releases. The ball that actually leaves the paddle predicts the next return substantially better than it predicts a long streak. Each observation is conditional on a successful preceding shot. Rows from one game share later outcomes. [All models and losses by game](report.json)

Could that predictor choose a better motor action? On 49 paired physical states, each of two actually scored strokes faced the same six independently sampled powered replies. We excluded each evaluated release from the flight training data. On the 32 development states the predicted preference chose the better stroke in 15 cases and the worse in two, with 15 ties. Its mean advantage in next-return rate over equal choice was 7.0 percentage points. On the 17 held states it chose the better stroke four times and the worse five times with eight ties. The mean advantage was −1.5 points, with a release-bootstrap interval from −7.8 to +3.9. Even with the achieved departure available, the regression did not transfer as an action selector. [All paired preferences and actual returns](paired.json) · [Multi-draw physical comparison](../tt55_paired_afterstate/README.md)
