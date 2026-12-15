# CL223 · An early trajectory needs a better camera clock

[Protocol](PROTOCOL.md) · [Observer](../../scripts/continual/arrival_clock.py) · [Trials](../../scripts/continual/arrival_trials.py) · [Scorer](../../scripts/continual/arrival_score.py) · [Results](results.json)

Keep the practiced joint paths, conditioning, first-choice rule and 52 earlier comparison inputs of [CL222](../cl222_path_condition/README.md). The original camera clock assumed constant horizontal velocity over much of the approach. Instead integrate drag through a bounce to the receive plane. Then learn a six-output correction from later incoming public packets. Each update fits a regularized linear prediction with recursive least squares. Use only the first 103 earlier earned shots for the initial observer. Continue after each prediction for the online control, independently by panel. All 155 tracks supplied a label. Check it precedes physical contact on the reference and updating branches. No new practice rollouts.

| Observer | Median timing error in ms A / B | Combined error in mm A / B | Legal A / B | Stable A / B |
|---|---:|---:|---:|---:|
| CL222 optical | 54.2 / 56.9 | 218 / 230 | 1 / 4 | 1 / 4 |
| Drag | 8.4 / 12.2 | 42 / 61 | 9 / 13 | 9 / 8 |
| Last residual | 7.5 / 5.8 | 58 / 55 | — | — |
| After 8 | 4.1 / 3.5 | 40 / 39 | — | — |
| After 32 | 4.7 / 4.7 | 31 / 34 | — | — |
| Mean offset | 5.6 / 4.6 | 43 / 41 | — | — |
| 40 successes | 4.2 / 3.0 | 26 / 37 | — | — |
| 63 faults | 4.2 / 4.7 | 30 / 31 | — | — |
| Learned clock only | 3.6 / 4.1 | 31 / 36 | 12 / 12 | 10 / 8 |
| All 103, frozen | 3.6 / 4.1 | 26 / 33 | 12 / 15 | 10 / 12 |
| Continue online | 3.6 / 3.6 | 26 / 30 | 12 / 16 | 10 / 13 |

Timing is absolute error. Combined is median Euclidean error in width, height and time converted at 4 m/s. The scoring reference extrapolates a short distance from the recorded native pre-step at contact or closest approach. It is independent of the later-camera target used in learning. Practice counts are unequal for the outcome subsets.

The online choice made three and four of the first five. Against CL161 it saved two and lost two on A, saved three and lost six on B. Giving the frozen learner four chances offered 17 and 24 legal, 17 and 22 stable, including 8 and 9 stable additions over CL161 with 0 and 1 stable losses. That is hindsight availability. Advance the public interface for a different test. The single extra online win over frozen disappears without its launch. See [CL224](../cl224_position_stream/README.md).

From the repository root in the CL161 environment, run `python -m scripts.continual.arrival_trials` for missing shards and `python -m scripts.continual.arrival_score` for verification. 1,054 branches and 71.35 worker CPU seconds.
