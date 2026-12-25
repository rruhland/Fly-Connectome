# CL1056 · Four apparently quiet paddles moved too much again

[Protocol](PROTOCOL.md) · [Fresh sessions](../../scripts/continual/unfamiliar_settling.py) · [Verification](../../scripts/continual/unfamiliar_settling_score.py) · [Results](results.json)

Four new sessions with two different two-mode responses, a long decay and a quicker single mode. Change the wrist camera delay assignment, grip sequence, side view seeds and drops. Keep the same initial camera estimation and continuous play. Evaluate the locked [CL1055](../cl1055_play_settling/README.md) predictions separately on the same physical histories, including four held offers.

| Evidence | Mean absolute error over 13 times | Error at original time | Mean wait, ms | Flags on selected window | Later violations |
|---|---:|---:|---:|---:|---:|
| Startup | .135 | .250 | 6.1 | 0 | 4 |
| First informative play | .105 | .194 | 8.3 | 0 | 4 |
| Latest informative play | .130 | .235 | 10.6 | 0 | 4 |
| All previous play | .120 | .218 | 8.3 | 0 | 4 |
| Another history | .192 | .240 | 15.2 | 2 | 3 |

**Learning from play transferred to quiet motion. Keeping every stroke lost to keeping the first informative one.** Evidence for learning comes from prediction error. None of the local variants reduced violations compared with the startup estimate. No timeout. Without any delay there were three flags. This experiment used shadow decisions. Commands remained stationary throughout the half-second measurement. The simulated release schedule was unchanged.

The 100 ms criterion missed oscillations. On offers 105601, 105608, 105614 and 105634 the selected window had .853, .771, .768 and .933 mm travel. Within the available later windows, travel peaked at 1.061, 1.142, 1.429 and 1.178 mm. The first later violations began one, two, one and three ticks after the indicated time. The interval checks overlap. Both earlier panels had zero such delayed violations under accumulated learning. Reproduction is in [the tests](../../tests/test_unfamiliar_settling.py). Evaluate a sustained window before treating any indicator as useful for hand placement. This diagnostic does not authorize physical operation.

In actual simulated play, four misses on 40 supervised drops, 14 active pairs, ten through contact four and 69 active hits. Best run five, median one. No early writes or held activations here. Passive initial contact, two-second play, familiar rendering and known task interface remain. No evidence of real-arm readiness.

Run `python -m scripts.continual.native_batch unfamiliar_settling 0 1 2 3` then `python -m scripts.continual.unfamiliar_settling_score`. Recorded Python work 284.96 CPU seconds, excluding Node.
