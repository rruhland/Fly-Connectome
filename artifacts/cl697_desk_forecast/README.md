# CL697 · Latest position matters more than updating the correction

[Protocol](PROTOCOL.md) · [Forecast code](../../scripts/continual/desk_forecast.cjs) · [Trial and paired scores](results.json) · [CL696 actuator fit](../cl696_desk_response/README.md)

**Stop this online correction.** Forecasting travel from the most recent measured angle reduced two-read absolute error from 0.219° to 0.150°. Learning a residual on ten earlier R7 activations and continuing through the eight R8 activations lowered it to 0.138°. The 8.4% gain over the simple anchor and 1.9% gain over the frozen correction missed the 10% and 5% criteria.

| Forecast | Two reads | First 160 ms | Later | Held | Three reads |
|---|---:|---:|---:|---:|---:|
| No motion | 0.2627 | 0.4637 | 0.2027 | 0.2004 | 0.3843 |
| Last velocity | 0.2982 | 0.3939 | 0.2705 | 0.2547 | 0.5007 |
| Last target held, predicted position | 0.2189 | 0.2254 | 0.2175 | 0.2122 | 0.2327 |
| Predicted travel from latest measured position | 0.1503 | 0.1896 | 0.1392 | 0.1403 | 0.1844 |
| R7 correction frozen | 0.1403 | 0.1633 | 0.1330 | 0.1451 | 0.1757 |
| R7 correction updated continuously | 0.1376 | 0.1543 | 0.1322 | 0.1445 | 0.1711 |
| R7 correction reset each activation | 0.1398 | 0.1635 | 0.1323 | 0.1454 | 0.1747 |
| New correction learned on R8 | 0.1433 | 0.1597 | 0.1385 | 0.1472 | 0.1759 |
| R7 correction with mismatched R8 labels | 0.1393 | 0.1617 | 0.1323 | 0.1405 | 0.1735 |

Mean absolute error in degrees. The first four columns refer to the same two-read forecast, with 189 total origins, 40 early and 149 later. In the held subset of 72, none of the three pitch targets changed between forecast and outcome. Held is a retrospective grouping. With the target held the online correction increased error vs the simple anchor. In the other 117 cases the corresponding score was 0.147° vs 0.169°. Subsets are averaged within activation before averaging activations. Two and three reads left 55–61 and 89–94 ms respectively from acknowledgement to observation. There were 181 eligible origins at three reads, with none lost to timing at either horizon. End-of-log origins without labels were excluded.

The continued correction beat the anchor in 7/8 activations but lost on 58 by 0.035°. It beat frozen in 6/8, losing on 51 and 52, the two with video. Its average advantage after removing the largest gain was 0.0022° over frozen. The first forecast of each activation favored continuing (0.043° vs frozen 0.048° and anchor 0.124°), but mismatching the new labels also scored 0.044°. The longer horizon missed both screens too. The apparent advantage is concentrated in the opening. This cannot establish learning useful to another strike.

## What changed

Forecast after each acknowledgement. The curve sees only available command history. Use its change over the nominal horizon from the **measured** angle, or the curve's absolute prediction. The learner fits a signed displacement correction on six features per joint, updating its regularized normal equations when a label arrives. This follows the predict-then-adapt order in [Padasip's RLS example](https://github.com/matousc89/padasip/blob/master/padasip/filters/rls.py), with a delayed label queue and a direct solve. The initial curve itself stays fixed for every comparison including cold. No later command, interval or encoder reading is supplied early.

These forecasts include the effect of any later actions chosen by the recorded policy. An improvement can arise from predicting how that policy continues. Forecasts are unsuitable as evidence that changing the drive would help. Test policy changes in a simulator with independently validated action response and ball motion. No private logs, hardware, live controller changes or measured return gains.

```sh
git fetch origin real-bouncing
node scripts/continual/desk_forecast.cjs | diff - artifacts/cl697_desk_forecast/results.json
```

The analysis and embedded checks for delayed learning, future mutation and identical information matrices ran in V8 on the pinned CSV via GitHub. The Node loader and native simulator await the cloud machine.
