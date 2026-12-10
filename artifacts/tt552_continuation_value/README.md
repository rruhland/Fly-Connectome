# TT552 · Can the next observed ball teach which current stroke helps?

**No native policy advanced.** Predicting expected continuation from the actual next camera-visible ball improved the value readout slightly on a separate small archive, but failed its whole-release calibration on the original cohort. Its proposed action changes were essentially a blanket shift toward one fixed correction. This does not support running another selector in physics.

## What the model learns

The value model sees the ordinary current optical ball position and velocity, not an opponent seed, teacher, future shot, contact clock, or actuator target. It uses 168 actually received shutter-stock balls and 144 actual successive visual states from 24 completed TT537 parent releases. It performs bounded, release-weighted ridge fitted policy evaluation for the unchanged motor controller. Its target is the actual own legal credit plus .72 times the estimated value of the next observed own receive. Later forecasts do not replace observed data in constructing the state. A genuine fault earns zero, a legal winner earns one, and an unavailable initial feed supplies no action-learning target. The model evaluates continuation *within an ordinary point*. A later independent serve after a won point is not credited to the current stroke. A future native exam would still use ordinary legitimate win carry.

This implements one conservative improvement step, not repeated policy iteration. The only allowed options are the TT540 randomized stock and two exact signed transverse feedback movements, giving 28 enrolled windows across eight of the original randomized parent releases (6 unchanged, 10 positive and 12 negative). Each had a genuine observed next stock-controlled cue or a known terminal. No unlabeled future frame or artificial no-reply fault is added. The action head learns the conditional value of **that stock next state**, not the value of recursively applying learned interventions on future receipts. Its matched comparison uses the same features, randomized trials, support and protection, but uses the actually scored *next legal return* instead of a learned next-state value. Exact physically supported action modes, a small current-pay protection term and wholly unseen release groups bound the design. The deployed input, had the gate passed, would have been only the present camera cue. There is no near-side planner, rollout, hidden state, supplied goal, or backpropagation. [Least-squares policy evaluation and improvement](https://www.jmlr.org/papers/v4/lagoudakis03a.html)

TT479 fitted discounted outcomes from each realized suffix. TT528 and TT540 used the current paid outcome and a noisy actually observed next paid outcome, without pooling the *observable successive state* across ordinary play. TT535 optimized its direct feedback parameters from repeated physical rewards. TT552 tests the new contribution of a learned stock continuation belief with the same actual current movements and a matched observed-next comparison.

## Independent calibration and the stopped actor

| Actual discounted reward within the point | Constant stock mean RMSE | Direct Monte Carlo tail fit RMSE | Bellman value RMSE | Bellman correlation |
| --- | ---: | ---: | ---: | ---: |
| Whole-release-held TT537, 168 cues over 24 parents | 1.265 | 1.488 | 1.446 | −.069 |
| Disjoint ordinary TT540 stock, 34 cues over eight parents | 1.217 | 1.362 | 1.168 | +.296 |

The second archive is a different eight-initial-release cohort, with nine underlying played release IDs after continuation. No actual randomized practice parent enters either stock calibration set. The external gain does not erase the negative independent-release prediction on the primary cohort. In particular, 30/34 archived stock screen states changed the proposed action relative to the factual comparison, but **all 30 chose the same positive transverse action**. Twenty-nine reversed stock abstention and one reversed a negative option. Both methods abstained on the other four. That is chiefly an action-frequency shift, not evidence for recognizing which outgoing flight produces an easier subsequent receive.

No held native alteration, arm rollout, sensor fit or data acquisition was run. Poor relative calibration prevents knowing whether the bootstrapped successor values would preserve legally answered returns or old paid strokes. Adding confidence bounds, reranking the same archived examples, choosing a new discount, or filling omitted states was not attempted. [Locked gate and action disagreements](archive-gate.json) · [Exact rejected fit, MC control and per-release forecasts](rejected-fit.json)

## Reproduce

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1
python -m scripts.experimental.tt552_continuation_value archive
python -m scripts.experimental.tt552_archive_checkpoint
python -m pytest -q tests/test_tt552_continuation_value.py
```

The reproducible rejected fit is deliberately not installed at the playable policy path.
