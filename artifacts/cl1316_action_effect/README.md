# CL1316 · Predict the effect of moving instead of holding

[Protocol](PROTOCOL.md) · [Filters](../../scripts/continual/effect_bank.py) · [Simulated interventions](../../scripts/continual/effect_probe.py) · [Evaluation](../../scripts/continual/effect_probe_score.py) · [Data](results.json)

**Keep the current simulated player's joint response for action selection.** Rolling [CL1315](../cl1315_body_choice/README.md) forward four times was useful on the recorded physical commands, but less accurate on the simulated effect of changing commands.

Use the CL1296 activation read and the first later read with two to five exchanges until the predicted next impact. On each of 61 prefixes compare issuing the actual pitch target once or holding the previous one. Keep each target for four intervals. All 31 unmodified active sequences reproduced unrounded measurements within 1e-9 degrees and the encoder values. No alternative branch trains any model. The evaluator supplies no room switches. It starts fresh transient histories at activation. The player has the extra history from preparation. Other models use active data alone.

| Forecast | Travel ° | Travel mm | Difference ° | Difference mm | Difference ° on return |
|---|---:|---:|---:|---:|---:|
| Frozen table | .254 | 3.118 | .184 | 2.592 | .181 |
| Reset linear each drop | .158 | 1.805 | .145 | 1.983 | .144 |
| Pooled linear | .182 | 1.373 | .117 | .462 | .122 |
| Desk-initialized linear | .185 | 1.371 | .115 | .378 | .121 |
| Protected linear | .121 | 1.273 | .105 | .987 | .097 |
| CL1315 recursive | .135 | 1.327 | .123 | .645 | .125 |
| Player with preparation | .089 | 1.087 | .057 | .630 | .057 |

Mean absolute errors. Degrees average over pitch axes. Millimeters use the local vertical tangent, omitting tool vibration. The last column revisits the two actuator families in rooms 2 and 3, with different surroundings. The protected linear version stores 16 previous per-attempt responses and weights them and the frozen table prior by errors since activation. CL1315 keeps two working copies, starting from Desk 65 attempts 41–50 and table alone. It holds mixture weights fixed while extrapolating. On this host the median simulated tick cost was .09 ms for linear updates and filter selection, .97 ms for CL1315 and 3.75 ms to project one four-step branch including copying. These are offline timings.

**Physical replay.** Given the next four recorded requests at intervals zero and five of Desk 65 attempts 51–58, CL1315 had .157° error vs .227° with the same early Desk history in a linear model. Vertical projection was much closer at 1.37 vs 1.40 mm. A table-initialized pooled model had .217° and 2.01 mm, and won the later windows on both measures. The matched linear control was added after the initial comparison. There is no alternative physical outcome to score.

Run `python -m scripts.continual.effect_probe_score` with the public Desk 65 Git object. CPU 3.82 s excluding the Node process.
