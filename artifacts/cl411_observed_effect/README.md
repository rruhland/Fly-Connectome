# CL411 · A better prediction did not improve the policy

[Protocol](PROTOCOL.md) · [Public measurement](../../scripts/continual/observed_effect_capture.py) · [Learner](../../scripts/continual/observed_effect.py) · [Prediction audit](../../scripts/continual/observed_effect_score.py) · [Held actions](../../scripts/continual/observed_effect_trials.py) · [Held scoring](../../scripts/continual/observed_effect_held.py) · [Prediction results](results.json) · [Native results](held_results.json) · [Tests](../../tests/test_observed_effect.py)

Replay the 81 CL410 single randomized practice attempts through the native arena. Reproduce the original cue state, then start a new public optical tracker. Score the same issued commands. All 81 awards matched. The shortest attempt executed 29 ticks, covering all 16 ticks of exploration. The CL369 reversal detector read 61 departing balls, all 52 wins, 9 of 14 contacted faults, and none of 15 misses. Median departing velocity error against the simulator audit was .056 m/s. Across perturbation dimensions and signs, visibility varied from 65.7% to 82.6%. Conditioning on visible outcomes can bias the inferred response.

For each readable departure, first predict the velocity from pre-action public context, with or without the attempted variations. Update the three-output ridge fit after observing it. The unrelated comparison supplies independent exploration signs with the same headroom and previously learned command change. The predictor used the actual ten variation coefficients and their achieved support. It received no native velocities, placements or unrevealed action labels.

| Squared velocity error on 30 readable departures after twelve starts | Mean m²/s² |
|---|---:|
| Public context alone | 1.2332 |
| Include the actual variation | 1.1437 |
| Unrelated signs | 1.2373 |

The actual variation helped on 25/30 compared with context alone and 21/30 vs unrelated signs. Both aggregate gains survive removing the best difference. This confirms limited predictive information in the assigned variations, with correlated attempts and visible outcomes only. It gives no evidence that the resulting inverse improves the arm.

Compile a direct motor correction by fitting the observed velocity profile of successful returns and using a damped inverse of the learned action coefficients. Apply only a bounded per-cycle correction to the CL404 small readout. Freeze it on 55 disjoint CL407 opportunities, matching CL410's unchanged commands and outcomes. Measure native returns and both ±1 mm shifts.

| Frozen readout | Contact | Legal | Stable | Saved / displaced |
|---|---:|---:|---:|---:|
| Original | 52 | 41 | 34 | 0/0 |
| Observed effect | 52 | 39 | 32 | 0/2 |
| Unrelated signs | 52 | 39 | 31 | 1/3 |
| Reversed | 53 | 41 | 31 | 1/1 |
| Constant | 52 | 42 | 32 | 1/0 |

**Stop this action family.** The learned correction displaced one later win in each half. The constant saved one opening while losing stability. No new complete-game comparison warranted. The goal of matching typical successful outgoing velocity can discard situation-specific differences. These tests do not isolate the cause.

Use CL161 settings. Run `python -m scripts.continual.native_batch observed_effect_capture 0 1 2 3`, `python -m scripts.continual.observed_effect_score`, `python -m scripts.continual.native_batch observed_effect_trials 0` and `python -m scripts.continual.observed_effect_held`. Replay used 352.40 worker CPU seconds in 124.37 seconds elapsed. 679 held native branches used 19.27 worker CPU seconds in 29.91 seconds elapsed.
