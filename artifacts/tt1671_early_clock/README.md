# TT1671 · Learning when a moving paddle will meet the ball

**Mean absolute timing error fell from 10.23 to 8.02 ms.** At the first visual trigger, 129–198 ms before contact on twelve [new table approaches](../tt1670_new_approach/README.md), use the last seven or fewer paired observations to estimate closing speed. Compare the current blade depth held fixed with the depth forecast from the learned shoulder response.

| Blade velocity estimate at projected contact | Mean vector error |
|---|---:|
| Requested motion, fixed depth timing | 0.0646 m/s |
| TT1069 lag, fixed depth timing | 0.0657 m/s |
| Requested motion, learned timing | 0.0575 m/s |
| Learned motion and timing | 0.0528 m/s |

The model uses 202 historical TT1623 joint samples, starting at control 14 and ending at the sight cue on each of 16 strokes. Convert angles to blade center coordinates with the TT1065 body map and the roll expected after return. Fit depth, height and shoulder angle against the sine and cosine of commanded stroke phase. At the cue project the incoming depth line to a moving blade, then differentiate the fitted motion there. This is an estimate for prescribed shoulder strokes at one frequency. It does not change the action.

The evaluator grades timing against first overlap and forward and vertical blade speed against travel over the last 1/480 second before contact. Timing improved on eight of twelve trajectories. Vector error also improved on eight. The [analysis plan](protocol.json) was saved after launching the TT1670 run and before examining its errors. The motion fit uses only older table observations.

[Results](summary.json) · [Runner](../../scripts/experimental/tt1671_early_clock.py) · [First-drop transfer and reproduction](../tt1672_delay_transfer/README.md)
