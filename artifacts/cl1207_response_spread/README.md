# CL1207 · Actual and simulated encoders after the same commands

[Protocol](PROTOCOL.md) · [Model](../../scripts/continual/response_spread.py) · [Replay](../../scripts/continual/response_spread_score.py) · [Results](results.json) · [Tests](../../tests/test_arm_match.py)

**The nominal simulator reversed the apparent benefit of recalling prior movements.** All conditions start the [CL1203](../cl1203_setup_review/README.md) predictors with the same real memory after ten activations, then update from their own observations. Compare recordings 51–58 using the real command sequence in degrees, quantized to encoder counts for simulation. Keep published precision at the learner. CL854 uses 30 Hz, nominal 7 + 25 ms delay and native joint order. It cannot represent irregular read timing. The player does not choose any new actions here.

| Observation source | Next change MAE ° | Held MAE ° | Reduction vs linear ° | Position MAE vs real ° | Abrupt turns | Same time, joint and direction / 6 |
|---|---:|---:|---:|---:|---:|---:|
| Recorded | .07079 | .04989 | +.01609 | 0 | 6 | 6 |
| Nominal | .04046 | .02706 | −.00218 | .20694 | 0 | 0 |
| Recurring + | .05907 | .05265 | +.00170 | .21279 | 4 | 1 |
| Recurring − | .05850 | .05423 | +.00294 | .21728 | 2 | 0 |
| Pooled correction | .05401 | .04803 | −.00413 | .19448 | 4 | 0 |
| Single-axis ensemble | .04410 | .03401 | −.00206 | .20789 | .7 | 0 |
| Multichannel ensemble | .05157 | .04149 | +.00160 | .20823 | 2.2 | 0 |

The two recurring disturbances use recorded motion from activation 56. The one coincident turn was on that activation. Removing 56 from evaluation and updates leaves four actual turns, zero matches and a .01593° benefit on the real observations vs a .00260° penalty on nominal ones. On the full real set the shoulder benefited most, .02473°, followed by elbow .01295° and wrist .01059°. All six recorded turns were at the shoulder.

The new ensemble learns position deviations from changes in commands two through nine reads earlier. Each earlier movement supplies one ridge fit. Average metrics over all ten models without selecting by test outcome. The pooled version fits all ten at once. The baseline response was also estimated on these earlier records. The pooled fit brought simulated positions closer but had four false turns and reversed the value of memory. No family passed. Preserve the quiet and signed stress comparisons, and test movement recall directly on real recordings. These command histories originated in real closed-loop play and cannot establish how different actions would have turned out.

Run `python -m scripts.continual.response_spread_score` with Node and the published Desk 65 Git object as in CL1203. Python CPU 2.02 s excluding Node.
