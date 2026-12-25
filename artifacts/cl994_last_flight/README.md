# CL994 · What did the learner take from a failed drop?

[Protocol](PROTOCOL.md) · [Counterfactuals](../../scripts/continual/last_flight.py) · [Verification](../../scripts/continual/last_flight_score.py) · [Results](results.json)

**Five first drops after an alignment change produced zero active hits. Using their visible flight helped the next attempt reach two active hits five times. Removing that one observation yielded one success.** Four extra pairs and 11 extra hits, with seven extra hits left after removing the largest individual gain. This is a post hoc diagnosis on a small simulation sample chosen because of [CL992](../cl992_slip_history/README.md)'s results.

Each branch starts from the complete learner history. Remove only the outcome of the last drop while preserving the images, prior estimate, all earlier measurements and current observation. Run the next drop. Then discard the branch. No success flag is needed to estimate the correction. A ball deflected by a passive contact can still teach the relationship between paddle appearance and outgoing motion. Missed activations with no observed flight provide no such evidence.

| Paired opportunities | Keep vs omit, active pairs | Through fourth | Hits | Mean absolute tilt |
|---|---:|---:|---:|---:|
| First follow-up after zero active hits (5) | 5 / 1 | 4 / 0 | 15 / 4 | .53° / 3.62° |
| First follow-up after one (2) | 1 / 1 | 1 / 0 | 4 / 2 | 1.07° / 2.92° |
| First follow-up after a pair (1) | 1 / 0 | 1 / 0 | 5 / 1 | .04° / 2.12° |
| All first follow-ups (8) | 7 / 2 | 6 / 0 | 24 / 7 | .60° / 3.26° |
| All later follow-ups (16) | 9 / 8 | 7 / 6 | 38 / 33 | .32° / .49° |

Later observations added one pair on 99213, and five active hits overall with a loss on 99275. Removing the best gain left three extra hits. Most benefit came straight after a change. No pair displaced. Each branch missed the same three activations and made no early command. In 24.07 matched active seconds, keeping vs omitting gave 14.17 vs 14.29 reversals/s, 2.16 vs 2.33 rapid turns/s, median speed 15.20 vs 15.14°/s and jerk per speed 703 vs 677. Retain this result for independent replication. Separate the two held-camera tests in CL992 from this comparison of releases only.

## Why the extra CL992 miss occurred

On 99283 the estimated preparation reduced residual tilt from 2.26° to .18° but also shifted the paddle relative to the ball. In all 15 side detections before release, horizontal separation was .773–.776 of detected paddle radius vs .693–.694 in the one-lesson control. [The release detector](../../scripts/continual/separation.py) needs five stable observations below .75 to establish its initial lock. The updated learner never acquired it. Both cameras saw the ball. Do not relax the lock criterion on this evidence. Test pre-release framing and preparation together.

With CL992 dependencies run `python -m scripts.continual.native_batch last_flight 0 1 2 3` then `python -m scripts.continual.last_flight_score`. Exactly five counterfactuals reused the verified preparation on that seed, 19 required new simulations. 110.13 Python CPU seconds excluding Node. Same assisted setup, passive opening and two-second limit.
