# CL578 · Predicting issued actions to choose adaptation speed

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/inverse_mix.py) · [Verifier](../../scripts/continual/inverse_mix_score.py) · [Evidence](results.json) · [Tests](../../tests/test_effect_resolution.py)

Learn 32 separate mixture weights from the error in predicting a past issued rate from the movement that followed it. Score the rapid and frozen table inverses **before** updating either the mixture or rapid inverse. The memories begin with identical coefficients but differ in precision. The rapid expert uses CL462 diagonal initialization. The original inverse retains the actual table practice moments. All six new players share a .1 m/s effort as in CL576. CL573 controls share their first collision, release, camera, survey, observation mask and posture.

| Flights in six seconds | High .69 | High 1.53 | Shifted .69 | Shifted 1.53 | Total |
|---|---:|---:|---:|---:|---:|
| Regular update | 5 | 18 | 9 | 17 | 49 |
| Frozen | 5 | 11 | 8 | 15 | 39 |
| Empty | 4 | 4 | 5 | 3 | 16 |
| Mixture | 5 | 14 | 9 | 17 | 45 |
| Rapid | 5 | 10 | 10 | 18 | 43 |
| Complementary weights | 5 | 8 | 9 | 18 | 40 |
| Prior speed maintenance | 5 | 9 | 11 | 13 | 38 |
| Stationary | 2 | 2 | 2 | 3 | 9 |

On every mixed trajectory the mixture predicted past actions more accurately than frozen and less accurately than rapid. The last 60 observations averaged rapid weights .16, .55, .51 and .92. Commands differed against regular after 146, 94, 84 and 108 ticks. Only the second flight count changed, losing four. There both arms lasted to the six-second limit. Motor p99 reached 22 ms for the mixture under competing load. No real-time clearance.

For comparison [FilterPy's multiple model estimator](https://github.com/rlabbe/filterpy/blob/master/filterpy/kalman/mmae.py#L199-L225) updates probability from measurement likelihood and pools states and covariances. Here every horizon uses an independent predictive weight with no probabilistic dynamics assumption. The supervised action label is endogenous. The fastest expert best explained that label but lost six flights against regular updates.

The regular controller gained 33 over empty and ten over frozen. The first changed command against frozen occurred at ticks 94, 126 and 132 on the last three starts and never on the first. This observationally selected control required replication before any learning claim. See CL580.

Use CL524 settings and run `python -m scripts.continual.native_batch inverse_mix 0 1 2 3` then `python -m scripts.continual.inverse_mix_score`. Reported CPU seconds were 594.03.
