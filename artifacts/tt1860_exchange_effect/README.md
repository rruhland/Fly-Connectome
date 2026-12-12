# Does the learner need the preceding stroke to predict trouble?

**The deficit on consecutive changes shrank across releases.** Use [TT1544](../tt1544_bounce_pressure/README.md) bounce thresholds, including deep deliveries and misses. A repeated change requires two successive transitions each changing at least two dimensions in the same point. The comparison excludes the first reply after the opening because that reply cannot qualify.

| Distinct earned arrivals | First reply | Other later replies | Repeated changes |
|---|---:|---:|---:|
| TT1366–1543 training | 34/54 | 13/29 | 7/25 |
| TT1605–1745 test | 30/47 | 17/34 | 12/25 |

Entries count legal returns. All 214 [TT1781](../tt1781_depth_cue/protocol.json) arrivals have distinct event prefixes, with 54 training and 47 test launches and no overlap. Among the 59 test arrivals eligible for repeated changes, 30 launches contribute. Only 16 contribute the 25 repeated changes.

## A prediction check

Fit failure with linear ridge regression on all 108 training arrivals using training standardization, penalty 24, an unpenalized intercept and clipping to [0,1]. The optical model uses the current swing onset track, projected lateral reach, time and ballistic depth. Extra inputs are the first preceding outgoing optical packet, elapsed controls, projected lateral displacement, and current joint readings, lag and motion. The audit additionally controls for measured bounce position, post-bounce speed, angle, rise and spin and their projected flight to y = −1.53 m. These additional measurements require future information and stay offline.

| Test subset | Current optical | Add stroke and recovery | Optical plus audit | Add stroke and recovery |
|---|---:|---:|---:|---:|
| All 106 | .208 | .238 | .203 | .226 |
| 59 eligible | .208 | .264 | .194 | .245 |
| 25 repeated | .193 | .249 | .187 | .236 |

Lower Brier score is better. On repeated changes the optical model with just the stroke scored .230 and with just recovery .217. The combined addition worsened the point estimate at all four penalties checked (6, 24, 96 and 384). Resampling whole test launches 10,000 times with fixed training fits gives a paired 95% percentile interval of −.010 to +.115 for the optical score change on repeated changes and +.018 to +.093 on all eligible replies. The small repeated subset permits a modest benefit.

The model with current optics and audit data predicted 58% failures on repeated changes and 46% on other eligible arrivals. Actual failures were 52% and 50%. This historical exploratory comparison provides no evidence for a special recovery trigger in this fit. It cannot isolate a causal effect of the previous stroke, which also influences the partner's next shot. Selection by survival, training uncertainty and unmodeled interactions remain.

[Scores](summary.json) · [Per-arrival data](rows.json) · [Analysis](../../scripts/experimental/tt1860_exchange_effect.py) · [Tests](../../tests/test_tt1860_exchange_effect.py)

From the repository root run the following.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.experimental.tt1860_exchange_effect
.venv/bin/python -m pytest -q tests/test_tt1860_exchange_effect.py
```
