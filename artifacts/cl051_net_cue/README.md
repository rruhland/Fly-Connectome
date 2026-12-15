# CL051 · Public prediction across the net

[Plan](PROTOCOL.md) · [Predictor](../../scripts/continual/net_cue.py) · [Individual forecasts](results.json)

At the first incoming crossing of y = +.10 m, predict what the usual optical forecast will say when the player commits. The later estimate supplies a target on faults as well as wins. The model uses no ball truth. This evaluates agreement between earlier and later forecasts. The physical location can differ from both.

Practice used 25 TT2260 arrivals. Each transferred model started separately on 18 TT2290 and 21 stand arrivals. The following are mean absolute disagreements in millimeters. Both groups had complete crossing coverage. On the stand all non-simple methods caught all eight high shots. Faults only raised three false alarms, the others one each. Simple caught all eight with none.

| Method | TT2290 first 5 / later / all | Stand first 5 / later / all | TT2290 high caught / false alarms |
|---|---|---|---|
| Simple | 172.2 / 87.0 / 110.7 | 23.9 / 42.0 / 37.7 | 6 / 0 |
| Continuing | 58.6 / 74.9 / 70.4 | 33.9 / 31.8 / 32.3 | 6 / 3 |
| Frozen | 60.4 / 70.5 / 67.7 | 32.6 / 39.6 / 38.0 | 6 / 2 |
| Reset | 165.7 / 96.8 / 115.9 | 30.9 / 43.3 / 40.4 | 5 / 3 |
| Wins only | 131.4 / 69.8 / 86.9 | 14.5 / 34.0 / 29.3 | 6 / 3 |
| Faults only | 85.6 / 108.1 / 101.8 | 71.5 / 37.3 / 45.5 | 5 / 0 |

Earlier experience reduced disagreement against reset on both panels. Frozen was better than continuing on TT2290, wins only was better on the stand, and the two missed high shots on TT2290 made both the simple and continuing predictors ineligible. On inspection, both had a positive early vertical velocity and the simple model omitted the upcoming bounce. [CL052](../cl052_upward_crossing/README.md) tests the physical assumption on separate observations. Reproduce with `.venv/bin/python -m scripts.continual.net_cue` and PYTHONPATH=.:src.
