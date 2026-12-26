# CL1313 · Learn which motion forecast to trust per joint

[Protocol](PROTOCOL.md) · [Model](../../scripts/continual/servo_state.py) · [Evaluation](../../scripts/continual/servo_state_score.py) · [Data](results.json)

**On the eight later Desk 65 activations, keeping prior experience and continuing to update beat both freezing and restarting on six of eight each.** The advantage over the strongest earlier memory was small, with wins on only four of eight. No model predicted any of the three reversals on holds.

Predict the next measured pitch change using the table-initialized linear response, feedback, prior movement residuals, and two lookups using servo gap, recent motion and last command increment with or without cross-axis similarity. Keep the latest 512 movement examples. Learn after observing each outcome. Discount per-axis losses by .97 and clip each new absolute error at five counts. Weight the five forecasts separately on shoulder, elbow and wrist. Earlier CL1204 comparators reproduced within 1e-10 on the overlapping panels.

| Mean absolute error in degrees | Adaptive | Frozen at split | New at split | Prior memory | Feedback |
|---|---:|---:|---:|---:|---:|
| Desk 65, practice 41–50, score 51–58 | .06946 | .07775 | .07558 | .07079 | .08216 |
| Guided simulation | .01927 | .02005 | .02147 | .02066 | .01899 |
| Soft mount simulation | .01698 | .01836 | .01907 | .01775 | .01746 |
| CL1310 simulation | .01695 | .01757 | .01930 | .01780 | .01754 |

Relative to prior memory on the real recordings, held error fell from .04989 to .04793° and the 95th percentile from .22923 to .21681°. Early error worsened from .05643 to .06796°. Each caught two of six reversals. False alarms fell from one to zero. The simulated histories include preparation and use a split after the first four offers. These scores pool eligible intervals. They measure prediction under recorded actions only.

Run `python -m scripts.continual.servo_state_score` with the [CL1312 recordings](../cl1312_real_reversals/README.md) available in Git. CPU 39.24 s.
