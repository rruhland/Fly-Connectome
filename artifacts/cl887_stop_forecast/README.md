# CL887 · Earlier drops helped estimate continued travel after interruption

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/stop_forecast.cjs) · [Branches](../../scripts/continual/stop_forecast.py) · [Estimator](../../scripts/continual/stop_forecast_score.py) · [Evidence](results.json) · [Tests](../../tests/test_motion_prior.py)

**Memory improved predictions. The table prior did not earn a behavior test.** On 17 activated drops following the first scheduled offer in each room, peak displacement error fell by 15.6% compared with restarting the estimator. An updating generic prior with the same previous drops recovered almost the entire gain. Worst underestimation was .429° with table memory vs .368° resetting. See [CL888](../cl888_recorded_holds/README.md) for the public physical recordings.

| Peak displacement MAE, degrees | First offer | Later, first five decisions | Later, all decisions |
|---|---:|---:|---:|
| Table, carry | .135 | .044 | .1022 |
| Table, reset | .135 | .064 | .1212 |
| Table, frozen | .231 | .061 | .2112 |
| Generic, carry | .120 | .056 | .1030 |
| Generic, reset | .120 | .064 | .1268 |
| Table, prior evidence rotated | .135 | .054 | .1565 |
| Assume stationary | 1.209 | .474 | 1.1731 |

Each of four histories includes six releases and one wait. Three first offers and 17 subsequent drops activated in [CL869 plain](../cl869_rebound_power/README.md). All contribute to chronological learning including preparations, missed releases and waits. Simulated mechanical state restarts between offers. Only measured encoder responses to past increments persist. Learn a three-axis eight-lag impulse response with a joint prior from table actions on synthetic actuators. Rotation cyclically shifts accumulated evidence across joints before the new offer. Each forecast integrates the remaining response to earlier commands with all future increments zero. Compare the reset coefficients to logged online weights.

At every permitted read before sending a new command, replay the same prefix and hold the preceding reference for 15 intervals at 30 Hz. Check unmodified simulation against recorded joint positions. Grade the maximum three-axis Euclidean displacement from that read over 500 ms. These alternative outcomes never enter memory. Weight calls equally within each activated offer, then average by offer. The 122 opening and 777 later interruptions overlap extensively. Removal of the most favorable later drop leaves .016° advantage over reset but −.001° against generic carry. The first five decisions show a larger prior effect in a small sample.

## Smoothness and stopping are different tests

On the seven activated drops matched to CL886 timing alone, the original and timing movements yielded 300 and 299 interruption branches. Mean turns over 500 ms fell from .786 to .629, but mean peak displacement rose from 1.179° to 1.225° and path from 1.589° to 1.613°. Each command history has its own active duration. The smaller reversal rate during play was insufficient to establish improved stopping. These measurements exclude wrist roll, pan, tool flex and subsequent ball interaction. No safety threshold, action change or physical claim.

Run `python -m scripts.continual.stop_forecast` and `python -m scripts.continual.stop_forecast_score` with CL886 dependencies. Python CPU 1.85 and 3.23 s excluding Node.
